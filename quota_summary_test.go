package acosmi

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"
)

// TestQuotaSummary_JSONUnmarshal 锚定 wire format 契约 — 后端字段名/类型变化必须立即报错.
func TestQuotaSummary_JSONUnmarshal(t *testing.T) {
	raw := `{
		"freeTotalEtu": 500000,
		"paidTotalEtu": 12000000,
		"freeBuckets": [
			{
				"bucketId": "free-1",
				"modelId": "*",
				"bucketClass": "GENERIC",
				"tokenQuota": 1000000,
				"tokenUsed": 500000,
				"tokenRemaining": 500000,
				"expiresAt": "2026-06-01T00:00:00Z"
			}
		],
		"paidBuckets": [
			{
				"bucketId": "paid-1",
				"modelId": "*",
				"bucketClass": "COMMERCIAL",
				"tokenQuota": 50000000,
				"tokenUsed": 38000000,
				"tokenRemaining": 12000000,
				"expiresAt": "2026-12-31T23:59:59Z"
			}
		],
		"nextFreeExpiresAt": "2026-06-01T00:00:00Z",
		"nextPaidExpiresAt": "2026-12-31T23:59:59Z"
	}`

	var s QuotaSummary
	if err := json.Unmarshal([]byte(raw), &s); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}

	if s.FreeTotalEtu != 500000 {
		t.Errorf("FreeTotalEtu want 500000 got %d", s.FreeTotalEtu)
	}
	if s.PaidTotalEtu != 12000000 {
		t.Errorf("PaidTotalEtu want 12000000 got %d", s.PaidTotalEtu)
	}
	if len(s.FreeBuckets) != 1 || s.FreeBuckets[0].BucketID != "free-1" {
		t.Errorf("FreeBuckets parse: %+v", s.FreeBuckets)
	}
	if len(s.PaidBuckets) != 1 || !s.PaidBuckets[0].IsCommercial() {
		t.Errorf("PaidBuckets / IsCommercial: %+v", s.PaidBuckets)
	}

	wantFree := time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC)
	if s.NextFreeExpiresAt == nil || !s.NextFreeExpiresAt.Equal(wantFree) {
		t.Errorf("NextFreeExpiresAt want %v got %v", wantFree, s.NextFreeExpiresAt)
	}
}

// TestQuotaSummary_EmptyBucketsAreSlices 空切片 vs nil — UI 不应吃 null.
func TestQuotaSummary_EmptyBucketsAreSlices(t *testing.T) {
	raw := `{
		"freeTotalEtu": 0,
		"paidTotalEtu": 0,
		"freeBuckets": [],
		"paidBuckets": []
	}`

	var s QuotaSummary
	if err := json.Unmarshal([]byte(raw), &s); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if s.FreeBuckets == nil {
		t.Error("FreeBuckets must be non-nil empty slice for UI safety")
	}
	if s.PaidBuckets == nil {
		t.Error("PaidBuckets must be non-nil empty slice")
	}
	if len(s.FreeBuckets) != 0 || len(s.PaidBuckets) != 0 {
		t.Error("empty arrays should yield len=0")
	}
	if s.NextFreeExpiresAt != nil || s.NextPaidExpiresAt != nil {
		t.Error("omitempty fields default to nil when absent")
	}
}

// TestQuotaSummary_PermanentBucketNoExpiresAt 永久桶 expiresAt nil 不破解析.
func TestQuotaSummary_PermanentBucketNoExpiresAt(t *testing.T) {
	raw := `{
		"freeTotalEtu": 5000000,
		"paidTotalEtu": 0,
		"freeBuckets": [
			{
				"bucketId": "perm-free",
				"modelId": "*",
				"bucketClass": "GENERIC",
				"tokenQuota": 5000000,
				"tokenUsed": 0,
				"tokenRemaining": 5000000
			}
		],
		"paidBuckets": []
	}`

	var s QuotaSummary
	if err := json.Unmarshal([]byte(raw), &s); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if s.FreeBuckets[0].ExpiresAt != nil {
		t.Error("permanent bucket expiresAt must be nil")
	}
	if s.NextFreeExpiresAt != nil {
		t.Error("permanent bucket → no NextFreeExpiresAt")
	}
}

// TestGetQuotaSummary_HTTPRoundtrip 端到端 client.GetQuotaSummary.
func TestGetQuotaSummary_HTTPRoundtrip(t *testing.T) {
	expected := QuotaSummary{
		FreeTotalEtu: 1000,
		PaidTotalEtu: 5000,
		FreeBuckets: []BucketRow{
			{BucketID: "f1", ModelID: "*", BucketClass: BucketClassGeneric, TokenRemaining: 1000},
		},
		PaidBuckets: []BucketRow{
			{BucketID: "p1", ModelID: "*", BucketClass: BucketClassCommercial, TokenRemaining: 5000},
		},
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/v4/entitlements/quota-summary" {
			t.Errorf("unexpected path %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": expected,
			"code": 0,
		})
	}))
	defer srv.Close()

	cli := testClient(t, srv.URL)

	got, err := cli.GetQuotaSummary(context.Background())
	if err != nil {
		t.Fatalf("GetQuotaSummary: %v", err)
	}

	if got.FreeTotalEtu != expected.FreeTotalEtu || got.PaidTotalEtu != expected.PaidTotalEtu {
		t.Errorf("totals mismatch: got=%+v want=%+v", got, expected)
	}
	if len(got.FreeBuckets) != 1 || got.FreeBuckets[0].BucketID != "f1" {
		t.Errorf("FreeBuckets mismatch: %+v", got.FreeBuckets)
	}
	if len(got.PaidBuckets) != 1 || !got.PaidBuckets[0].IsCommercial() {
		t.Errorf("PaidBuckets mismatch: %+v", got.PaidBuckets)
	}
}

// TestBucketInfo_FreePaidFields 校验 BucketInfo 新增的 Free/Paid 字段反序列化.
func TestBucketInfo_FreePaidFields(t *testing.T) {
	raw := `{
		"quotaEtu": 10000,
		"usedEtu": 3000,
		"remainingEtu": 7000,
		"sharedPoolEtu": 0,
		"bucketClass": "COMMERCIAL",
		"freeRemainingEtu": 2000,
		"paidRemainingEtu": 5000
	}`
	var b BucketInfo
	if err := json.Unmarshal([]byte(raw), &b); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if b.FreeRemainingEtu != 2000 {
		t.Errorf("FreeRemainingEtu want 2000 got %d", b.FreeRemainingEtu)
	}
	if b.PaidRemainingEtu != 5000 {
		t.Errorf("PaidRemainingEtu want 5000 got %d", b.PaidRemainingEtu)
	}
	// 旧字段保留兼容
	if b.RemainingEtu != 7000 {
		t.Errorf("RemainingEtu (legacy) want 7000 got %d", b.RemainingEtu)
	}
}

// TestBucketRow_IsCommercial 大小写不敏感.
func TestBucketRow_IsCommercial(t *testing.T) {
	cases := []struct {
		class string
		want  bool
	}{
		{"COMMERCIAL", true},
		{"commercial", true},
		{"Commercial", true},
		{"GENERIC", false},
		{"generic", false},
		{"", false},
	}
	for _, c := range cases {
		r := &BucketRow{BucketClass: c.class}
		if got := r.IsCommercial(); got != c.want {
			t.Errorf("IsCommercial(%q) want %v got %v", c.class, c.want, got)
		}
	}
	var nilRow *BucketRow
	if nilRow.IsCommercial() {
		t.Error("nil receiver must be safe")
	}
}

// =============================================================================
// 订阅双池展示契约 (D-14 / §4.8 / §5 P5-SDK) — 三方共用契约 fixture 的 Go 侧钉子
//
// testdata/ 下四份 fixture 与 acosmi-sdk-ts/test/fixtures、acosmi-sdk-rust/tests/fixtures 是同字节副本
// (各 SDK 子目录会被镜像成独立仓, 所以每边各持一份). Go 网关 (P5-Go) 与 CrabCode (P5-CrabCode) 以它为准.
//
// 契约核心是「缺席 ≠ 0」: 老合同没有 F 池, 老网关不认识 F 池, 两种情况 freePool 整个键都不在响应里.
// =============================================================================

type fixtureEnvelope[T any] struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
	Data    T      `json:"data"`
}

func readFixture(t *testing.T, name string) []byte {
	t.Helper()
	b, err := os.ReadFile("testdata/" + name)
	if err != nil {
		t.Fatalf("read fixture %s: %v", name, err)
	}
	return b
}

// fixtureData 取信封里的 data 原始字节 (保持网关下发的键集, 供 round-trip 逐键比对).
func fixtureData(t *testing.T, name string) json.RawMessage {
	t.Helper()
	var env fixtureEnvelope[json.RawMessage]
	if err := json.Unmarshal(readFixture(t, name), &env); err != nil {
		t.Fatalf("unmarshal envelope %s: %v", name, err)
	}
	return env.Data
}

func decodeQuotaFixture(t *testing.T, name string) QuotaSummary {
	t.Helper()
	var s QuotaSummary
	if err := json.Unmarshal(fixtureData(t, name), &s); err != nil {
		t.Fatalf("unmarshal %s: %v", name, err)
	}
	return s
}

// checkTwoPoolContract 把 P5 契约的值域写成可执行断言; fixture 被篡改成契约外的值时必须返回 error.
func checkTwoPoolContract(s *QuotaSummary) error {
	if fp := s.FreePool; fp != nil {
		if fp.Unit != QuotaUnitMicroCredit {
			return fmt.Errorf("freePool.unit = %q, want %q", fp.Unit, QuotaUnitMicroCredit)
		}
		if fp.EligibleModels == nil {
			return fmt.Errorf("freePool.eligibleModels 缺席 (空集必须是 [], 不能是缺席)")
		}
		if fp.Quota <= 0 {
			return fmt.Errorf("freePool.quota = %d, 额度 0 的池不下发", fp.Quota)
		}
		if fp.Remaining != fp.Quota-fp.Used {
			return fmt.Errorf("freePool.remaining = %d, want quota-used = %d", fp.Remaining, fp.Quota-fp.Used)
		}
	}
	switch s.CreditUnit {
	case "", CreditUnitOfficialCNY, CreditUnitCostCNY:
	default:
		return fmt.Errorf("creditUnit = %q, 契约值域是 %q | %q", s.CreditUnit, CreditUnitOfficialCNY, CreditUnitCostCNY)
	}
	return nil
}

// jsonEqual 判定两段 JSON 语义相等 (键序/空白无关, 数值按 float64 比).
func jsonEqual(t *testing.T, a, b []byte) bool {
	t.Helper()
	var x, y any
	if err := json.Unmarshal(a, &x); err != nil {
		t.Fatalf("jsonEqual a: %v", err)
	}
	if err := json.Unmarshal(b, &y); err != nil {
		t.Fatalf("jsonEqual b: %v", err)
	}
	return reflect.DeepEqual(x, y)
}

// TestQuotaSummary_TwoPoolFixture_RoundTrip 新合同 fixture: 逐值读取 + 双向 round-trip (不丢键、不凭空多键).
func TestQuotaSummary_TwoPoolFixture_RoundTrip(t *testing.T) {
	raw := fixtureData(t, "quota-summary.two-pool.json")
	s := decodeQuotaFixture(t, "quota-summary.two-pool.json")

	fp := s.FreePool
	if fp == nil {
		t.Fatal("FreePool must be non-nil for the two-pool fixture")
	}
	if fp.Quota != 19_950_000_000 || fp.Used != 500_000_000 || fp.Remaining != 19_450_000_000 {
		t.Errorf("freePool numbers: %+v", fp)
	}
	if want := time.Date(2026, 11, 17, 0, 0, 0, 0, time.UTC); fp.ExpiresAt == nil || !fp.ExpiresAt.Equal(want) {
		t.Errorf("freePool.expiresAt want %v got %v", want, fp.ExpiresAt)
	}
	if fp.Unit != QuotaUnitMicroCredit {
		t.Errorf("freePool.unit = %q", fp.Unit)
	}
	if want := []string{"deepseek-flash", "qwen3.7-flash", "ZHIPU/GLM-5.3-Flash"}; !reflect.DeepEqual(fp.EligibleModels, want) {
		t.Errorf("eligibleModels want %v got %v", want, fp.EligibleModels)
	}
	if s.CreditUnit != CreditUnitOfficialCNY {
		t.Errorf("creditUnit = %q, want %q", s.CreditUnit, CreditUnitOfficialCNY)
	}

	// subscriptionPool 语义不变 = 付费池 P, 且与 freePool 是两个独立对象; paidTotalEtu 仍是 P.remaining.
	p := s.SubscriptionPool
	if p == nil {
		t.Fatal("SubscriptionPool must be non-nil")
	}
	if p.Quota != 44_900_000_000 || p.Remaining != 40_700_000_000 || p.Unit != QuotaUnitMicroCredit {
		t.Errorf("subscriptionPool numbers: %+v", p)
	}
	if p.Quota == fp.Quota {
		t.Error("subscriptionPool and freePool must not be the same pool")
	}
	if s.PaidTotalEtu != p.Remaining {
		t.Errorf("paidTotalEtu %d != subscriptionPool.remaining %d", s.PaidTotalEtu, p.Remaining)
	}
	if s.FreeTotalEtu == fp.Remaining {
		t.Error("freeTotalEtu (GENERIC) must not be confused with freePool.remaining")
	}
	if p.BoosterRemaining == nil || *p.BoosterRemaining != 5_000_000_000 || p.BoosterCount == nil || *p.BoosterCount != 1 {
		t.Errorf("booster triple lost: %+v", p)
	}
	if len(s.WindowLimits) != 2 || s.WindowFiveHourContinueEnabled == nil || !*s.WindowFiveHourContinueEnabled {
		t.Fatalf("window fields lost: %+v / %v", s.WindowLimits, s.WindowFiveHourContinueEnabled)
	}
	if s.WindowLimits[0].InflightHeldCredits == nil || *s.WindowLimits[0].InflightHeldCredits != 30_000_000 {
		t.Errorf("5h inflightHeldCredits lost: %+v", s.WindowLimits[0])
	}
	if s.WindowLimits[1].InflightHeldCredits != nil || s.WindowLimits[1].ResetAt != nil {
		t.Errorf("weekly window must keep absent keys absent (not 0): %+v", s.WindowLimits[1])
	}
	if err := checkTwoPoolContract(&s); err != nil {
		t.Errorf("contract: %v", err)
	}

	// 方向 1: fixture → struct → JSON, 必须与 fixture 的 data 逐键语义相等 (struct 没有吞键, 也没有凭空加键).
	out, err := json.Marshal(s)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if !jsonEqual(t, raw, out) {
		t.Errorf("fixture → struct → JSON drifted from fixture\n got: %s\nwant: %s", out, raw)
	}
	// 方向 2: JSON → struct 再回到 struct, 结构完全相同.
	var again QuotaSummary
	if err := json.Unmarshal(out, &again); err != nil {
		t.Fatalf("unmarshal again: %v", err)
	}
	if !reflect.DeepEqual(s, again) {
		t.Errorf("struct → JSON → struct not identical:\n%+v\n%+v", s, again)
	}
}

// TestQuotaSummary_LegacyFixture 老合同/老网关: freePool、creditUnit 键不存在, 且 re-marshal 后仍不存在 (缺席 ≠ 0).
func TestQuotaSummary_LegacyFixture(t *testing.T) {
	raw := fixtureData(t, "quota-summary.legacy.json")
	s := decodeQuotaFixture(t, "quota-summary.legacy.json")

	if s.FreePool != nil {
		t.Fatalf("legacy FreePool must be nil (not a zero pool), got %+v", s.FreePool)
	}
	if s.CreditUnit != "" {
		t.Errorf("legacy CreditUnit must be empty, got %q", s.CreditUnit)
	}
	// 正向对照: legacy 响应本身完整可读, 上面不是因为整个响应没解出来.
	if s.SubscriptionPool == nil || s.SubscriptionPool.Quota != 44_900_000_000 || len(s.WindowLimits) != 2 {
		t.Errorf("legacy body not fully decoded: %+v", s)
	}
	if err := checkTwoPoolContract(&s); err != nil {
		t.Errorf("contract: %v", err)
	}

	out, err := json.Marshal(s)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(out, &keys); err != nil {
		t.Fatalf("unmarshal keys: %v", err)
	}
	for _, k := range []string{"freePool", "creditUnit"} {
		if _, ok := keys[k]; ok {
			t.Errorf("re-marshalled legacy body must not contain %q (absent must stay absent): %s", k, out)
		}
	}
	if !jsonEqual(t, raw, out) {
		t.Errorf("legacy fixture → struct → JSON drifted\n got: %s\nwant: %s", out, raw)
	}
}

// TestQuotaSummary_LegacyAndTwoPoolDifferByTwoKeys 追加式: 老客户端读新响应, 其余字段逐值不变.
func TestQuotaSummary_LegacyAndTwoPoolDifferByTwoKeys(t *testing.T) {
	var two, legacy map[string]json.RawMessage
	if err := json.Unmarshal(fixtureData(t, "quota-summary.two-pool.json"), &two); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(fixtureData(t, "quota-summary.legacy.json"), &legacy); err != nil {
		t.Fatal(err)
	}
	var extra []string
	for k, v := range two {
		lv, ok := legacy[k]
		if !ok {
			extra = append(extra, k)
			continue
		}
		if !jsonEqual(t, v, lv) {
			t.Errorf("key %q changed between legacy and two-pool: %s vs %s", k, lv, v)
		}
	}
	if len(extra) != 2 || !((extra[0] == "freePool" && extra[1] == "creditUnit") || (extra[0] == "creditUnit" && extra[1] == "freePool")) {
		t.Errorf("two-pool should add exactly freePool+creditUnit, added %v", extra)
	}
	if len(legacy) != len(two)-2 {
		t.Errorf("legacy has keys two-pool lacks: %d vs %d", len(legacy), len(two))
	}
}

// oldClientQuotaSummary 订阅双池之前的客户端形状 (只认老字段): 新响应喂给它必须原样解出, 不报错 (旧客户端零破坏).
type oldClientQuotaSummary struct {
	FreeTotalEtu      int64       `json:"freeTotalEtu"`
	PaidTotalEtu      int64       `json:"paidTotalEtu"`
	FreeBuckets       []BucketRow `json:"freeBuckets"`
	PaidBuckets       []BucketRow `json:"paidBuckets"`
	NextFreeExpiresAt *time.Time  `json:"nextFreeExpiresAt,omitempty"`
	NextPaidExpiresAt *time.Time  `json:"nextPaidExpiresAt,omitempty"`
}

func TestQuotaSummary_OldClientReadsTwoPoolBody(t *testing.T) {
	raw := fixtureData(t, "quota-summary.two-pool.json")
	var old oldClientQuotaSummary
	if err := json.Unmarshal(raw, &old); err != nil {
		t.Fatalf("old client must decode the new body: %v", err)
	}
	cur := decodeQuotaFixture(t, "quota-summary.two-pool.json")
	if old.FreeTotalEtu != cur.FreeTotalEtu || old.PaidTotalEtu != cur.PaidTotalEtu ||
		!reflect.DeepEqual(old.FreeBuckets, cur.FreeBuckets) || !reflect.DeepEqual(old.PaidBuckets, cur.PaidBuckets) ||
		!reflect.DeepEqual(old.NextFreeExpiresAt, cur.NextFreeExpiresAt) || !reflect.DeepEqual(old.NextPaidExpiresAt, cur.NextPaidExpiresAt) {
		t.Errorf("old fields changed meaning: %+v vs %+v", old, cur)
	}
}

// TestGetQuotaSummary_FixtureOverHTTP 端到端: 网关字节 → GetQuotaSummary, 新旧各一份.
func TestGetQuotaSummary_FixtureOverHTTP(t *testing.T) {
	for _, tc := range []struct {
		name     string
		fixture  string
		wantPool bool
		wantUnit string
	}{
		{"two-pool", "quota-summary.two-pool.json", true, CreditUnitOfficialCNY},
		{"legacy", "quota-summary.legacy.json", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := readFixture(t, tc.fixture)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/api/v4/entitlements/quota-summary" {
					t.Errorf("unexpected path %s", r.URL.Path)
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(body)
			}))
			defer srv.Close()

			got, err := testClient(t, srv.URL).GetQuotaSummary(context.Background())
			if err != nil {
				t.Fatalf("GetQuotaSummary: %v", err)
			}
			if (got.FreePool != nil) != tc.wantPool {
				t.Fatalf("FreePool presence = %v, want %v", got.FreePool != nil, tc.wantPool)
			}
			if got.CreditUnit != tc.wantUnit {
				t.Errorf("CreditUnit = %q, want %q", got.CreditUnit, tc.wantUnit)
			}
			if tc.wantPool && got.FreePool.Remaining != 19_450_000_000 {
				t.Errorf("FreePool.Remaining = %d", got.FreePool.Remaining)
			}
			if err := checkTwoPoolContract(got); err != nil {
				t.Errorf("contract: %v", err)
			}
		})
	}
}

// TestQuotaSummary_ContractTamper 篡改 → 契约校验必红 (内存篡改; 文件级篡改见证据包 tamper-checks.md).
func TestQuotaSummary_ContractTamper(t *testing.T) {
	tamper := func(name string, mutate func(*QuotaSummary)) {
		t.Run(name, func(t *testing.T) {
			s := decodeQuotaFixture(t, "quota-summary.two-pool.json")
			mutate(&s)
			if err := checkTwoPoolContract(&s); err == nil {
				t.Errorf("tampered fixture passed the contract check")
			}
		})
	}
	tamper("freePool.unit=CREDIT", func(s *QuotaSummary) { s.FreePool.Unit = "CREDIT" })
	tamper("creditUnit=USD", func(s *QuotaSummary) { s.CreditUnit = "USD" })
	tamper("eligibleModels absent", func(s *QuotaSummary) { s.FreePool.EligibleModels = nil })
	tamper("remaining != quota-used", func(s *QuotaSummary) { s.FreePool.Remaining = 1 })

	t.Run("empty eligibleModels is legal and differs from absent", func(t *testing.T) {
		s := decodeQuotaFixture(t, "quota-summary.two-pool.json")
		s.FreePool.EligibleModels = []string{}
		if err := checkTwoPoolContract(&s); err != nil {
			t.Errorf("[] must be legal: %v", err)
		}
	})

	t.Run("legacy read as having freePool must fail", func(t *testing.T) {
		s := decodeQuotaFixture(t, "quota-summary.legacy.json")
		// 这就是「错误的展示端」: 假定 freePool 一定存在. 契约要把它抓出来.
		if s.FreePool != nil {
			t.Fatal("legacy fixture unexpectedly has freePool")
		}
		mustHaveFreePool := func(s *QuotaSummary) error {
			if s.FreePool == nil {
				return fmt.Errorf("freePool absent")
			}
			return nil
		}
		if err := mustHaveFreePool(&s); err == nil {
			t.Error("reading legacy as two-pool must be an error")
		}
	})
}

// TestManagedModel_FreePoolEligible_TriState 目录条目 freePoolEligible: true / false / 缺席 三态, 且缺席不被序列化成 false.
func TestManagedModel_FreePoolEligible_TriState(t *testing.T) {
	var two fixtureEnvelope[[]ManagedModel]
	if err := json.Unmarshal(readFixture(t, "managed-models.two-pool.json"), &two); err != nil {
		t.Fatal(err)
	}
	want := map[string]bool{"deepseek-flash": true, "ZHIPU/GLM-5.3-Flash": true, "qwen3.8-max": false, "kimi-k3": false}
	if len(two.Data) != len(want) {
		t.Fatalf("catalog entries = %d", len(two.Data))
	}
	for _, m := range two.Data {
		w, ok := want[m.ModelID]
		if !ok {
			t.Errorf("unexpected model %s", m.ModelID)
			continue
		}
		if m.FreePoolEligible == nil || *m.FreePoolEligible != w {
			t.Errorf("%s FreePoolEligible = %v, want &%v", m.ModelID, m.FreePoolEligible, w)
		}
	}

	var legacy fixtureEnvelope[[]ManagedModel]
	if err := json.Unmarshal(readFixture(t, "managed-models.legacy.json"), &legacy); err != nil {
		t.Fatal(err)
	}
	if len(legacy.Data) != len(want) {
		t.Fatalf("legacy catalog entries = %d", len(legacy.Data))
	}
	for _, m := range legacy.Data {
		if m.FreePoolEligible != nil {
			t.Errorf("%s: legacy FreePoolEligible must be nil (not &false), got &%v", m.ModelID, *m.FreePoolEligible)
		}
		out, err := json.Marshal(m)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(out), "freePoolEligible") {
			t.Errorf("%s: nil FreePoolEligible must not be serialized (absent stays absent): %s", m.ModelID, out)
		}
	}

	// &false 必须被序列化出来 (与缺席区分), 且 round-trip 稳定.
	f := false
	out, _ := json.Marshal(ManagedModel{ID: "x", ModelID: "x", FreePoolEligible: &f})
	if !strings.Contains(string(out), `"freePoolEligible":false`) {
		t.Errorf("&false must serialize explicitly: %s", out)
	}
}

// TestManagedModels_FixtureOverHTTP 端到端: ListModels 透传 freePoolEligible.
func TestManagedModels_FixtureOverHTTP(t *testing.T) {
	body := readFixture(t, "managed-models.two-pool.json")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}))
	defer srv.Close()

	models, err := testClient(t, srv.URL).ListModels(context.Background())
	if err != nil {
		t.Fatalf("ListModels: %v", err)
	}
	var eligible []string
	for _, m := range models {
		if m.FreePoolEligible != nil && *m.FreePoolEligible {
			eligible = append(eligible, m.ModelID)
		}
	}
	if want := []string{"deepseek-flash", "ZHIPU/GLM-5.3-Flash"}; !reflect.DeepEqual(eligible, want) {
		t.Errorf("eligible via ListModels = %v, want %v", eligible, want)
	}
}

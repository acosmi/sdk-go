package acosmi

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// OpenAI 线流式转换器与 TS 参照（acosmi-sdk-ts/src/models/adapters/openai.ts::OpenAIStreamConverter）
// 的行为对齐闸门。真源：docs/audit/2026-09-17-SDK-OpenAI流式转换器与TS参照不一致-根因审计与实施方案.md
// 的 §3.2 差异表 G-1..G-11 与 §5.5 的 PR-4 / PR-5。
//
// 这些用例钉的是「被改坏时变红」，不是「打印发生了什么」——每条都配了正向或负向对照，
// 用来证明断言钉的是真行为而不是「随便什么都过」。
//
// 转换器层的公共辅助（feedOpenAIFrames / parseOpenAIConverterEvents / assertOpenAIBlocksWellFormed /
// openAIEventNames / expectSingleMessageCloseAtEnd / primeOpenAILineModelForTest）住在
// adapter_openai_stream_usage_test.go，同包直接复用，不另造第二套。

// ---------------------------------------------------------------------------
// 帧构造
// ---------------------------------------------------------------------------

// openAIToolDeltaFrame 构造一帧只带 tool_calls 增量的 chunk。
//
// 直接收 map 而不是带类型的参数：本组用例要钉的恰恰是「这个键不存在」——缺 index、缺 id、
// arguments 是对象——带类型的 builder 结构上表达不出「缺席」与「零值」的区别。
func openAIToolDeltaFrame(toolCalls ...map[string]any) string {
	tcs := make([]any, 0, len(toolCalls))
	for _, tc := range toolCalls {
		tcs = append(tcs, tc)
	}
	frame, _ := json.Marshal(map[string]any{
		"id": "c1",
		"choices": []any{map[string]any{
			"index": 0,
			"delta": map[string]any{"tool_calls": tcs},
		}},
	})
	return string(frame)
}

// openAIReasoningFrame 构造一帧只带 reasoning_content 的 chunk（GLM / DeepSeek 等 reasoning 模型形态）。
func openAIReasoningFrame(text string) string {
	frame, _ := json.Marshal(map[string]any{
		"id": "c1",
		"choices": []any{map[string]any{
			"index": 0,
			"delta": map[string]any{"reasoning_content": text},
		}},
	})
	return string(frame)
}

// ---------------------------------------------------------------------------
// 事件读取
// ---------------------------------------------------------------------------

type openAIBlockStart struct {
	index int
	block map[string]any
}

// openAIBlockStarts 按出现顺序取出全部 content_block_start 的 index 与 content_block。
func openAIBlockStarts(t *testing.T, events []openAIParsedEvent) []openAIBlockStart {
	t.Helper()
	var starts []openAIBlockStart
	for _, ev := range events {
		if ev.name != "content_block_start" {
			continue
		}
		idx, ok := ev.payload["index"].(float64)
		if !ok {
			t.Fatalf("content_block_start has no numeric index: %v", ev.payload)
		}
		block, ok := ev.payload["content_block"].(map[string]any)
		if !ok {
			t.Fatalf("content_block_start has no content_block object: %v", ev.payload)
		}
		starts = append(starts, openAIBlockStart{index: int(idx), block: block})
	}
	return starts
}

// openAIPartialJSONByIndex 按 block index 聚合 input_json_delta 的 partial_json 拼接结果。
func openAIPartialJSONByIndex(t *testing.T, events []openAIParsedEvent) map[int]string {
	t.Helper()
	out := map[int]string{}
	for _, ev := range events {
		if ev.name != "content_block_delta" {
			continue
		}
		delta, ok := ev.payload["delta"].(map[string]any)
		if !ok || delta["type"] != "input_json_delta" {
			continue
		}
		idx, ok := ev.payload["index"].(float64)
		if !ok {
			t.Fatalf("content_block_delta has no numeric index: %v", ev.payload)
		}
		part, ok := delta["partial_json"].(string)
		if !ok {
			t.Fatalf("input_json_delta has no string partial_json: %v", delta)
		}
		out[int(idx)] += part
	}
	return out
}

// openAIStopIndexes 按出现顺序取出全部 content_block_stop 的 index。
func openAIStopIndexes(t *testing.T, events []openAIParsedEvent) []int {
	t.Helper()
	var out []int
	for _, ev := range events {
		if ev.name != "content_block_stop" {
			continue
		}
		idx, ok := ev.payload["index"].(float64)
		if !ok {
			t.Fatalf("content_block_stop has no numeric index: %v", ev.payload)
		}
		out = append(out, int(idx))
	}
	return out
}

func requireValidJSON(t *testing.T, label, s string) {
	t.Helper()
	var probe any
	if err := json.Unmarshal([]byte(s), &probe); err != nil {
		t.Fatalf("%s = %q is not valid JSON: %v", label, s, err)
	}
}

// ---------------------------------------------------------------------------
// G-1：缺 index 的两个 tool_call 不得共用一个块
// ---------------------------------------------------------------------------

func TestIndexLessToolCallsDoNotShareABlock(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(
			map[string]any{"id": "call_1", "function": map[string]any{"name": "a", "arguments": `{"x":1}`}},
			map[string]any{"id": "call_2", "function": map[string]any{"name": "b", "arguments": `{"y":2}`}},
		),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 2 {
		t.Fatalf("content_block_start 数量 = %d，want 2（两个 tool_call 各一个块）: %v", len(starts), openAIEventNames(all))
	}
	if starts[0].block["id"] != "call_1" || starts[1].block["id"] != "call_2" {
		t.Fatalf("两个块的 id = %v / %v，want call_1 / call_2", starts[0].block["id"], starts[1].block["id"])
	}
	assertOpenAIBlocksWellFormed(t, all)

	partials := openAIPartialJSONByIndex(t, all)
	if len(partials) != 2 {
		t.Fatalf("带参数的块数 = %d，want 2: %v", len(partials), partials)
	}
	if got := partials[starts[0].index]; got != `{"x":1}` {
		t.Fatalf("call_1 参数 = %q，want {\"x\":1}", got)
	}
	if got := partials[starts[1].index]; got != `{"y":2}` {
		t.Fatalf("call_2 参数 = %q，want {\"y\":2}", got)
	}
	for idx, s := range partials {
		requireValidJSON(t, "block "+string(rune('0'+idx))+" arguments", s)
	}
}

// TestIndexedToolCallsStillGetDistinctBlocks 是上一条的正向对照：带 index 的常规形态同样是两个块，
// 各自参数合法 —— 证明上一条钉的是「缺 index 时也要分块」，不是「不管怎样都分块」。
func TestIndexedToolCallsStillGetDistinctBlocks(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(
			map[string]any{"index": 0, "id": "call_1", "function": map[string]any{"name": "a", "arguments": `{"x":1}`}},
			map[string]any{"index": 1, "id": "call_2", "function": map[string]any{"name": "b", "arguments": `{"y":2}`}},
		),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 2 {
		t.Fatalf("content_block_start 数量 = %d，want 2", len(starts))
	}
	assertOpenAIBlocksWellFormed(t, all)
	partials := openAIPartialJSONByIndex(t, all)
	if partials[starts[0].index] != `{"x":1}` || partials[starts[1].index] != `{"y":2}` {
		t.Fatalf("参数分块错误: %v", partials)
	}
}

// TestIndexLessToolCallContinuationSticksToTheSameBlock 钉 resolveToolKey 的第三级降级：
// 既没有 index 也没有 id 的后续增量沿用上一个键，而不是另开一个块。
func TestIndexLessToolCallContinuationSticksToTheSameBlock(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{"id": "call_1", "function": map[string]any{"name": "a", "arguments": `{"x":`}}),
		openAIToolDeltaFrame(map[string]any{"function": map[string]any{"arguments": `1}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 1 {
		t.Fatalf("content_block_start 数量 = %d，want 1（续片必须落回同一个块）", len(starts))
	}
	assertOpenAIBlocksWellFormed(t, all)
	if got := openAIPartialJSONByIndex(t, all)[starts[0].index]; got != `{"x":1}` {
		t.Fatalf("拼接参数 = %q，want {\"x\":1}", got)
	}
}

// ---------------------------------------------------------------------------
// G-5：thinking 之后直接 tool_calls，两块必须占不同 index
// ---------------------------------------------------------------------------

func TestThinkingThenToolCallsTakeDistinctIndexes(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIReasoningFrame("想一下"),
		openAIToolDeltaFrame(map[string]any{"index": 0, "id": "call_1", "function": map[string]any{"name": "f", "arguments": `{"a":1}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 2 {
		t.Fatalf("content_block_start 数量 = %d，want 2: %v", len(starts), openAIEventNames(all))
	}
	if starts[0].block["type"] != "thinking" || starts[0].index != 0 {
		t.Fatalf("第一个块 = (%v, index %d)，want (thinking, 0)", starts[0].block["type"], starts[0].index)
	}
	if starts[1].block["type"] != "tool_use" || starts[1].index != 1 {
		t.Fatalf("第二个块 = (%v, index %d)，want (tool_use, 1)", starts[1].block["type"], starts[1].index)
	}

	// start / delta / stop 严格配对：撤回 tool_calls 分支的 thinking 关闭 + 递增，这里会撞
	// 「index 0 started while still open」；关块用错索引则撞「stop targets index N which is not open」。
	assertOpenAIBlocksWellFormed(t, all)
}

// TestCloseContentBlocksClosesThinkingAtItsOwnIndex 是 G-5 后半（closeContentBlocks 的 thinking 分支
// 必须用 thinkingBlockIndex）的独立闸门。
//
// 为什么是白盒：有了 G-5 前半之后，任何会推进 blockIndex 的事件（开 text 块 / 开 tool 块）都顺手把
// thinking 关掉了，于是黑盒帧序里 closeContentBlocks 跑到 thinking 分支时 blockIndex 恒等于
// thinkingBlockIndex —— 两种写法产出逐字相同，黑盒用例**结构上**照不到这一半。这一半是防御性契约：
// 它保证的是「关 thinking 用的是 thinking 自己的 index」，与当前帧序能不能走到无关。直接构造状态
// 才能把它钉住。
func TestCloseContentBlocksClosesThinkingAtItsOwnIndex(t *testing.T) {
	conv := newOpenAIStreamConverter()
	conv.messageStarted = true
	conv.thinkingStarted = true
	conv.thinkingBlockIndex = 0
	conv.blockIndex = 3 // 别的块推进过游标

	events := conv.closeContentBlocks(nil)
	parsed := parseOpenAIConverterEvents(t, events)
	stops := openAIStopIndexes(t, parsed)
	if len(stops) != 1 || stops[0] != 0 {
		t.Fatalf("thinking 的 content_block_stop index = %v，want [0]（thinking 自己打开时占的 index）", stops)
	}
	if !conv.thinkingStopped {
		t.Fatal("closeContentBlocks 关了 thinking 却没置 thinkingStopped")
	}
}

// ---------------------------------------------------------------------------
// G-2：每片重发全量参数的上游必须去重
// ---------------------------------------------------------------------------

func TestFullArgsResendYieldsOneValidJSON(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{"index": 0, "id": "call_1", "function": map[string]any{"name": "f", "arguments": `{"a":`}}),
		openAIToolDeltaFrame(map[string]any{"index": 0, "function": map[string]any{"arguments": `{"a":1`}}),
		openAIToolDeltaFrame(map[string]any{"index": 0, "function": map[string]any{"arguments": `{"a":1}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 1 {
		t.Fatalf("content_block_start 数量 = %d，want 1", len(starts))
	}
	got := openAIPartialJSONByIndex(t, all)[starts[0].index]
	if got != `{"a":1}` {
		t.Fatalf("拼接参数 = %q，want {\"a\":1}", got)
	}
	requireValidJSON(t, "拼接参数", got)
}

// TestTrueIncrementalArgsAreNotDeduplicated 是上一条的正向对照，也是 §5.6 点名的风险闸门：
// 真增量流必须逐片原样透传，去重不得把正常内容吃掉。
//
// 第二片刻意比第一片**长**：判据若被放宽成「只要更长就只发差值」，这一条立刻红（拼出
// `{"city":ancisco"}`），而严格前缀判据下它必须绿。
func TestTrueIncrementalArgsAreNotDeduplicated(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{"index": 0, "id": "call_1", "function": map[string]any{"name": "f", "arguments": `{"city":`}}),
		openAIToolDeltaFrame(map[string]any{"index": 0, "function": map[string]any{"arguments": `"san francisco"}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	deltas := 0
	for _, ev := range all {
		if ev.name != "content_block_delta" {
			continue
		}
		if d, ok := ev.payload["delta"].(map[string]any); ok && d["type"] == "input_json_delta" {
			deltas++
		}
	}
	if deltas != 2 {
		t.Fatalf("input_json_delta 条数 = %d，want 2（两片真增量各自透传）", deltas)
	}

	starts := openAIBlockStarts(t, all)
	got := openAIPartialJSONByIndex(t, all)[starts[0].index]
	if got != `{"city":"san francisco"}` {
		t.Fatalf("拼接参数 = %q，want {\"city\":\"san francisco\"}", got)
	}
	requireValidJSON(t, "拼接参数", got)
}

// ---------------------------------------------------------------------------
// G-3：arguments 是对象时落成 JSON 串，而不是整帧报错
// ---------------------------------------------------------------------------

func TestToolCallArgumentsObjectIsStringifiedNotRejected(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{
			"index": 0, "id": "call_1",
			"function": map[string]any{"name": "f", "arguments": map[string]any{"city": "sf"}},
		}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 1 {
		t.Fatalf("content_block_start 数量 = %d，want 1", len(starts))
	}
	got := openAIPartialJSONByIndex(t, all)[starts[0].index]
	if strings.Contains(got, "object Object") || strings.Contains(got, "map[") {
		t.Fatalf("partial_json = %q 含占位形态，want 真正的 JSON 串", got)
	}
	var back map[string]any
	if err := json.Unmarshal([]byte(got), &back); err != nil {
		t.Fatalf("partial_json = %q 解析失败: %v", got, err)
	}
	if back["city"] != "sf" {
		t.Fatalf("partial_json 解回 = %v，want {city: sf}", back)
	}
}

// TestToolCallArgumentsNullEmitsNoDelta 是负向对照：null / 缺席 / 空串都不该产出 input_json_delta
// （对齐 TS 侧 `fn?.arguments` 对 undefined、null、空串三者一律跳过的判据），
// 证明上一条钉的是「对象被字符串化」而不是「什么都往外发」。
func TestToolCallArgumentsNullEmitsNoDelta(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{
			"index": 0, "id": "call_1",
			"function": map[string]any{"name": "f", "arguments": nil},
		}),
		openAIToolDeltaFrame(map[string]any{"index": 0}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	if partials := openAIPartialJSONByIndex(t, all); len(partials) != 0 {
		t.Fatalf("input_json_delta = %v，want 零条", partials)
	}
	assertOpenAIBlocksWellFormed(t, all)
}

// ---------------------------------------------------------------------------
// G-4：未列出的 finish_reason 原样透传
// ---------------------------------------------------------------------------

func TestUnlistedFinishReasonIsPassedThrough(t *testing.T) {
	// 实况：content_filter 必须原样到达下游 —— 压成 end_turn 会把内容审查拦截伪装成正常结束。
	for _, reason := range []string{"content_filter", "function_call"} {
		conv := newOpenAIStreamConverter()
		_, all := feedOpenAIFrames(t, conv,
			openAIContentFrame("hi"),
			openAIFinishFrame(reason, nil),
			"[DONE]",
		)
		delta := expectSingleMessageCloseAtEnd(t, all)
		inner, _ := delta["delta"].(map[string]any)
		if inner["stop_reason"] != reason {
			t.Fatalf("finish_reason %q ⇒ stop_reason %v，want 原样透传", reason, inner["stop_reason"])
		}
	}

	// 负向对照：三个已列出的值仍按各自的映射走 —— 证明上面钉的是透传，不是「随便什么都过」。
	for _, tc := range []struct{ finish, want string }{
		{"stop", "end_turn"},
		{"tool_calls", "tool_use"},
		{"length", "max_tokens"},
	} {
		conv := newOpenAIStreamConverter()
		_, all := feedOpenAIFrames(t, conv,
			openAIContentFrame("hi"),
			openAIFinishFrame(tc.finish, nil),
			"[DONE]",
		)
		delta := expectSingleMessageCloseAtEnd(t, all)
		inner, _ := delta["delta"].(map[string]any)
		if inner["stop_reason"] != tc.want {
			t.Fatalf("finish_reason %q ⇒ stop_reason %v，want %q", tc.finish, inner["stop_reason"], tc.want)
		}
	}
}

// ---------------------------------------------------------------------------
// G-9：缺 id / 缺 name 时省略该键，不写空串
// ---------------------------------------------------------------------------

func TestMissingIDAndNameKeysAreOmittedNotEmptyStrings(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(map[string]any{"index": 0, "function": map[string]any{"arguments": `{"a":1}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != 1 {
		t.Fatalf("content_block_start 数量 = %d，want 1", len(starts))
	}
	if _, ok := starts[0].block["id"]; ok {
		t.Fatalf("content_block 含 id 键 = %v，缺 id 的上游必须省略该键", starts[0].block["id"])
	}
	if _, ok := starts[0].block["name"]; ok {
		t.Fatalf("content_block 含 name 键 = %v，缺 name 的上游必须省略该键", starts[0].block["name"])
	}

	// 正向对照：带 id / name 时两个键都在且值正确 —— 证明上面钉的是「缺席才省略」，不是「永远不写」。
	conv2 := newOpenAIStreamConverter()
	_, all2 := feedOpenAIFrames(t, conv2,
		openAIToolDeltaFrame(map[string]any{"index": 0, "id": "call_1", "function": map[string]any{"name": "f", "arguments": `{"a":1}`}}),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)
	block := openAIBlockStarts(t, all2)[0].block
	if block["id"] != "call_1" || block["name"] != "f" {
		t.Fatalf("content_block = %v，want id=call_1 name=f", block)
	}
}

// ---------------------------------------------------------------------------
// G-6：tool 块的关闭顺序 = 打开顺序
// ---------------------------------------------------------------------------

func TestToolBlockStopsFollowInsertionOrder(t *testing.T) {
	const n = 6
	calls := make([]map[string]any, 0, n)
	for i := 0; i < n; i++ {
		calls = append(calls, map[string]any{
			"index":    i,
			"id":       "call_" + string(rune('a'+i)),
			"function": map[string]any{"name": "f", "arguments": `{"a":1}`},
		})
	}

	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv,
		openAIToolDeltaFrame(calls...),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)

	starts := openAIBlockStarts(t, all)
	if len(starts) != n {
		t.Fatalf("content_block_start 数量 = %d，want %d", len(starts), n)
	}
	want := make([]int, 0, n)
	for _, s := range starts {
		want = append(want, s.index)
	}
	got := openAIStopIndexes(t, all)
	if len(got) != len(want) {
		t.Fatalf("content_block_stop 数量 = %d，want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("content_block_stop 顺序 = %v，want 与打开顺序相同的 %v", got, want)
		}
	}
}

// ---------------------------------------------------------------------------
// G-8：choices 不是数组时零事件、不报错
// ---------------------------------------------------------------------------

func TestNonArrayChoicesYieldsZeroEventsNotAStreamError(t *testing.T) {
	conv := newOpenAIStreamConverter()

	events, done, err := conv.Convert(`{"id":"c1","choices":{"0":{"delta":{"content":"hi"}}}}`)
	if err != nil {
		t.Fatalf("choices 非数组的帧不该报错，got %v", err)
	}
	if done {
		t.Fatal("choices 非数组的帧不该声明流结束")
	}
	if len(events) != 0 {
		t.Fatalf("choices 非数组的帧应零事件，got %v", openAIEventNames(parseOpenAIConverterEvents(t, events)))
	}

	// 正向对照：转换器没被这一帧弄坏，后续正常帧照常处理。
	_, all := feedOpenAIFrames(t, conv,
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)
	names := openAIEventNames(all)
	if len(names) == 0 || names[0] != "message_start" {
		t.Fatalf("异形帧之后的事件序列 = %v，want 以 message_start 开头", names)
	}
	expectSingleMessageCloseAtEnd(t, all)
}

// ---------------------------------------------------------------------------
// G-10：关块后重置 textStarted
// ---------------------------------------------------------------------------

func TestCloseContentBlocksResetsTextStarted(t *testing.T) {
	conv := newOpenAIStreamConverter()
	feedOpenAIFrames(t, conv,
		openAIContentFrame("hi"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)
	if conv.textStarted {
		t.Fatal("closeContentBlocks 关了 text 块却没置 textStarted = false")
	}
}

// ---------------------------------------------------------------------------
// G-11：ParseStreamLine 只校验 JSON 合法性
// ---------------------------------------------------------------------------

func TestParseStreamLineAcceptsNonIntegerUsage(t *testing.T) {
	a := &OpenAIAdapter{}

	// 实况：这条路径原样透传 chunk、一个字段都不读，不得因为 usage 计数不是整数、
	// arguments 是对象这类「SDK 自己用不到的字段」而否决整帧。
	for _, tc := range []struct{ name, data string }{
		{"usage 计数为字符串", `{"choices":[],"usage":{"prompt_tokens":"13171","completion_tokens":"16","total_tokens":"13187"}}`},
		{"usage 计数为小数", `{"choices":[],"usage":{"prompt_tokens":13171.5,"completion_tokens":16,"total_tokens":13187}}`},
		{"arguments 为对象", `{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":{"city":"sf"}}}]}}]}`},
		{"choices 非数组", `{"choices":{"0":{}}}`},
	} {
		evt, done, err := a.ParseStreamLine("", tc.data)
		if err != nil {
			t.Fatalf("%s: ParseStreamLine err = %v，want nil", tc.name, err)
		}
		if done {
			t.Fatalf("%s: done = true，want false", tc.name)
		}
		if evt.Data != tc.data {
			t.Fatalf("%s: Data 被改写 = %q，want 原样透传", tc.name, evt.Data)
		}
	}

	// 正向对照：真正非法的 JSON 仍然报错 —— 证明校验没有被整条拆掉。
	for _, bad := range []string{`{"choices":`, `not json`, `{"a":1} trailing`} {
		if _, _, err := a.ParseStreamLine("", bad); err == nil {
			t.Fatalf("非法 JSON %q 必须报错", bad)
		}
	}

	// 负向对照：[DONE] 仍然是流结束标记。
	if _, done, err := a.ParseStreamLine("", "[DONE]"); err != nil || !done {
		t.Fatalf("[DONE] ⇒ (done=%v, err=%v)，want (true, nil)", done, err)
	}
}

// ---------------------------------------------------------------------------
// G-7：OpenAI 线上的网关错误帧必须浮出到 errCh
// ---------------------------------------------------------------------------

// runOpenAILineRawStream 起一个 httptest 服务端按原样写出给定的 SSE 行（调用方自己写 event: / data:），
// 经 ChatMessagesStream 收集调用方拿到的事件与错误。
// 与 adapter_openai_stream_usage_test.go 的 runOpenAILineStream 的区别：那个只会写 data: 行，
// 表达不出「带 event: failed 的错误帧」这个形态。
func runOpenAILineRawStream(t *testing.T, sse string) ([]openAIParsedEvent, error) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		_, _ = w.Write([]byte(sse))
		flusher.Flush()
	}))
	defer srv.Close()

	const modelID = "openai-line-model"
	c := newTestClient(t, srv.URL)
	primeOpenAILineModelForTest(c, modelID)

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	evCh, errCh := c.ChatMessagesStream(ctx, modelID, ChatRequest{
		RawMessages: []any{map[string]any{"role": "user", "content": "hi"}},
	})
	var received []StreamEvent
	for ev := range evCh {
		received = append(received, ev)
	}
	return parseOpenAIConverterEvents(t, received), <-errCh
}

func TestGatewayFailedEventSurfacesAsError(t *testing.T) {
	const errPayload = `{"errorCode":"quota_exhausted","stage":"provider","error":"upstream 429 quota","message":"额度不足","retryable":false}`
	events, err := runOpenAILineRawStream(t,
		"data: "+openAIContentFrame("PONG")+"\n\n"+
			"event: failed\ndata: "+errPayload+"\n\n")

	if err == nil {
		t.Fatal("event: failed 的错误帧必须浮出到 errCh，实际零错误（被静默吞掉）")
	}
	var se *StreamError
	if !errorsAs(err, &se) {
		t.Fatalf("errCh 收到 %T: %v，want *StreamError", err, err)
	}
	if se.Code != "quota_exhausted" {
		t.Fatalf("StreamError.Code = %q，want quota_exhausted", se.Code)
	}
	if se.Stage != "provider" {
		t.Fatalf("StreamError.Stage = %q，want provider", se.Stage)
	}
	if !strings.Contains(se.RawError, "429") {
		t.Fatalf("StreamError.RawError = %q，want 含上游原文 429", se.RawError)
	}
	// 错误帧本身不得被当成内容事件透传给调用方。
	for _, ev := range events {
		if ev.name == "failed" || ev.name == "error" {
			t.Fatalf("错误帧泄漏进事件流: %v", ev)
		}
	}
}

// TestGatewayErrorEventSurfacesAsError 覆盖 Anthropic 协议的 event: error 名（与 failed 同档路由）。
func TestGatewayErrorEventSurfacesAsError(t *testing.T) {
	const errPayload = `{"type":"error","error":{"type":"overloaded_error","message":"上游连接中断"},"errorCode":"upstream_disconnect","retryable":true,"message":"上游连接中断","stage":"provider"}`
	_, err := runOpenAILineRawStream(t, "event: error\ndata: "+errPayload+"\n\n")
	if err == nil {
		t.Fatal("event: error 的错误帧必须浮出到 errCh")
	}
	var se *StreamError
	if !errorsAs(err, &se) {
		t.Fatalf("errCh 收到 %T: %v，want *StreamError", err, err)
	}
	if se.Code != "upstream_disconnect" || !se.Retryable {
		t.Fatalf("StreamError = %+v，want Code=upstream_disconnect Retryable=true", se)
	}
}

// TestNormalOpenAILineStreamDoesNotSurfaceAnError 是上两条的正向对照：没有错误帧的正常流零错误，
// 且照常收口 —— 证明新增的 failed/error 判断没有把正常帧误判成错误。
func TestNormalOpenAILineStreamDoesNotSurfaceAnError(t *testing.T) {
	events, err := runOpenAILineRawStream(t,
		"data: "+openAIContentFrame("PONG")+"\n\n"+
			"data: "+openAIFinishFrame("stop", nil)+"\n\n"+
			"data: "+openAIUsageTailFrame+"\n\n"+
			"data: [DONE]\n\n")
	if err != nil {
		t.Fatalf("正常流不该有错误，got %v", err)
	}
	expectSingleMessageCloseAtEnd(t, events)
}

// TestOpenAILineIgnoresNonErrorEventNames 是负向对照：OpenAI 分支现在会读 currentEvent 了，
// 但只有 failed / error 两个名字算错误 —— 上游若给别的 event 名（OpenAI SSE 通常压根没有 event: 行，
// 但网关与兼容实现会带），必须照常当成 chunk 走转换器，不能被误判成错误。
func TestOpenAILineIgnoresNonErrorEventNames(t *testing.T) {
	_, err := runOpenAILineRawStream(t,
		"event: chunk\ndata: "+openAIContentFrame("PONG")+"\n\n"+
			"event: chunk\ndata: "+openAIFinishFrame("stop", nil)+"\n\n"+
			"data: [DONE]\n\n")
	if err != nil {
		t.Fatalf("非错误 event 名不该被判成错误，got %v", err)
	}
}

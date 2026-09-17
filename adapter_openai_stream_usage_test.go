package acosmi

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

// [W-QUAD-CHAIN-20260914] OpenAI 线流式 usage 不得丢失。
//
// 移植自 TS 侧 src/core/openai-line-stream-usage.test.ts 的全部用例，以及 test/openai-stream-converter.test.ts
// 中与 [DONE] 收尾相关的两条用例。
//
// 上游在 stream_options.include_usage 为 true 时的帧序：内容帧 → 带 finish_reason 的帧 →
// {"choices":[],"usage":{...}} → data: [DONE]。修复前转换器对没有 choices 的帧整帧返回零事件，而 finish_reason
// 帧上已经发出了不带 usage 的 message_delta + message_stop，经 Go SDK 走 OpenAI 线的流式调用 usage 恒缺。
//
// 契约：usage 出现在紧挨唯一 message_stop 之前的那个 message_delta 里；字段映射与非流式路径相同（只搬
// prompt_tokens / completion_tokens），缓存 / 推理明细不映射、不做净额换算；缺席或不可用的计数不写键。

// openAIUsageTailFrame 与 TS 侧用例的 USAGE_TAIL_FRAME 是同一份数据：没有 choices，只带 usage，含缓存与推理明细。
const openAIUsageTailFrame = `{"choices":[],"usage":{"prompt_tokens":13171,"completion_tokens":16,"total_tokens":13187,"completion_tokens_details":{"reasoning_tokens":14},"prompt_tokens_details":{"cached_tokens":13056}}}`

// openAIUsageTailWant 是尾帧搬运后的期望 usage：只有两个键，数值原样（input_tokens 是 13171，不是 13171 − 13056）。
func openAIUsageTailWant() map[string]any {
	return map[string]any{"input_tokens": 13171.0, "output_tokens": 16.0}
}

func openAIContentFrame(text string) string {
	frame, _ := json.Marshal(map[string]any{
		"id":     "c1",
		"object": "chat.completion.chunk",
		"choices": []any{map[string]any{
			"index":         0,
			"delta":         map[string]any{"content": text},
			"finish_reason": nil,
		}},
	})
	return string(frame)
}

// openAIFinishFrame 构造带 finish_reason 的帧；usage 为 nil 时帧上没有 usage 键。
func openAIFinishFrame(reason string, usage map[string]any) string {
	body := map[string]any{
		"id":     "c1",
		"object": "chat.completion.chunk",
		"choices": []any{map[string]any{
			"index":         0,
			"delta":         map[string]any{},
			"finish_reason": reason,
		}},
	}
	if usage != nil {
		body["usage"] = usage
	}
	frame, _ := json.Marshal(body)
	return string(frame)
}

func openAIToolCallFrame(index int, id, name, args string) string {
	frame, _ := json.Marshal(map[string]any{
		"id": "c1",
		"choices": []any{map[string]any{
			"index": 0,
			"delta": map[string]any{
				"tool_calls": []any{map[string]any{
					"index":    index,
					"id":       id,
					"function": map[string]any{"name": name, "arguments": args},
				}},
			},
		}},
	})
	return string(frame)
}

type openAIParsedEvent struct {
	name    string
	payload map[string]any
}

func parseOpenAIConverterEvents(t *testing.T, events []StreamEvent) []openAIParsedEvent {
	t.Helper()
	parsed := make([]openAIParsedEvent, 0, len(events))
	for _, ev := range events {
		var payload map[string]any
		if err := json.Unmarshal([]byte(ev.Data), &payload); err != nil {
			t.Fatalf("event %q carries non-object data %q: %v", ev.Event, ev.Data, err)
		}
		parsed = append(parsed, openAIParsedEvent{name: ev.Event, payload: payload})
	}
	return parsed
}

func openAIEventNames(events []openAIParsedEvent) []string {
	names := make([]string, 0, len(events))
	for _, ev := range events {
		names = append(names, ev.name)
	}
	return names
}

func assertDeepEqual(t *testing.T, label string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s = %#v, want %#v", label, got, want)
	}
}

// feedOpenAIFrames 逐帧喂入转换器，同时记下每一帧各自产出的事件名 —— 断言「收尾在哪一帧发出」要用。
func feedOpenAIFrames(t *testing.T, conv *openAIStreamConverter, frames ...string) ([][]string, []openAIParsedEvent) {
	t.Helper()
	var steps [][]string
	var all []openAIParsedEvent
	for i, frame := range frames {
		events, done, err := conv.Convert(frame)
		if err != nil {
			t.Fatalf("frame %d %s: Convert error: %v", i, frame, err)
		}
		if wantDone := frame == "[DONE]"; done != wantDone {
			t.Fatalf("frame %d %s: done = %v, want %v", i, frame, done, wantDone)
		}
		parsed := parseOpenAIConverterEvents(t, events)
		steps = append(steps, openAIEventNames(parsed))
		all = append(all, parsed...)
	}
	return steps, all
}

// expectSingleMessageCloseAtEnd 断言整条流恰好一个 message_delta 与一个 message_stop，message_stop 收尾且
// message_delta 紧挨在它之前；返回那个 message_delta 的 payload。
func expectSingleMessageCloseAtEnd(t *testing.T, all []openAIParsedEvent) map[string]any {
	t.Helper()
	names := openAIEventNames(all)
	deltas, stops := 0, 0
	for _, name := range names {
		switch name {
		case "message_delta":
			deltas++
		case "message_stop":
			stops++
		}
	}
	if deltas != 1 || stops != 1 {
		t.Fatalf("want exactly one message_delta and one message_stop, got %d and %d in %v", deltas, stops, names)
	}
	last := len(names) - 1
	if names[last] != "message_stop" || names[last-1] != "message_delta" {
		t.Fatalf("stream must end with message_delta, message_stop; got %v", names)
	}
	return all[last-1].payload
}

// assertOpenAIBlocksWellFormed 校验 content_block 的 start / delta / stop 严格配对：start 时该 index 不能已打开，
// delta 与 stop 必须指向打开中的 index，流末没有未关闭的块。返回 content_block_stop 的个数。
func assertOpenAIBlocksWellFormed(t *testing.T, all []openAIParsedEvent) int {
	t.Helper()
	open := map[int]bool{}
	stops := 0
	for i, ev := range all {
		if ev.name != "content_block_start" && ev.name != "content_block_delta" && ev.name != "content_block_stop" {
			continue
		}
		raw, ok := ev.payload["index"].(float64)
		if !ok {
			t.Fatalf("event %d %s has no numeric index: %v", i, ev.name, ev.payload)
		}
		index := int(raw)
		switch ev.name {
		case "content_block_start":
			if open[index] {
				t.Fatalf("event %d: index %d started while still open", i, index)
			}
			open[index] = true
		case "content_block_delta":
			if !open[index] {
				t.Fatalf("event %d: delta targets index %d which is not open", i, index)
			}
		case "content_block_stop":
			if !open[index] {
				t.Fatalf("event %d: stop targets index %d which is not open", i, index)
			}
			delete(open, index)
			stops++
		}
	}
	if len(open) != 0 {
		t.Fatalf("blocks left open at end of stream: %v", open)
	}
	return stops
}

// ---------------------------------------------------------------------------
// 转换器层
// ---------------------------------------------------------------------------

func TestOpenAIStreamConverter_UsageTailAfterFinishReason(t *testing.T) {
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		openAIUsageTailFrame,
		"[DONE]",
	)
	assertDeepEqual(t, "content frame events", steps[0], []string{"message_start", "content_block_start", "content_block_delta"})
	// finish_reason 帧只关块
	assertDeepEqual(t, "finish_reason frame events", steps[1], []string{"content_block_stop"})
	// 尾帧到达即收尾
	assertDeepEqual(t, "usage tail frame events", steps[2], []string{"message_delta", "message_stop"})
	// [DONE] 不重复收口
	assertDeepEqual(t, "[DONE] events", steps[3], []string{})

	if stops := assertOpenAIBlocksWellFormed(t, all); stops != 1 {
		t.Fatalf("content_block_stop count = %d, want 1", stops)
	}
	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
		"usage": openAIUsageTailWant(),
	})
}

func TestOpenAIStreamConverter_UsageInFinishReasonFrame(t *testing.T) {
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("PONG"),
		openAIFinishFrame("length", map[string]any{"prompt_tokens": 20, "completion_tokens": 3, "total_tokens": 23}),
		"[DONE]",
	)
	assertDeepEqual(t, "finish_reason frame events", steps[1], []string{"content_block_stop", "message_delta", "message_stop"})
	assertDeepEqual(t, "[DONE] events", steps[2], []string{})

	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "max_tokens"},
		"usage": map[string]any{"input_tokens": 20.0, "output_tokens": 3.0},
	})
}

func TestOpenAIStreamConverter_UsageOnChoicesFrameWhileDeferred(t *testing.T) {
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		`{"id":"c1","choices":[{"index":0,"delta":{},"finish_reason":null}],"usage":{"prompt_tokens":30,"completion_tokens":4,"total_tokens":34}}`,
		"[DONE]",
	)
	assertDeepEqual(t, "finish_reason frame events", steps[1], []string{"content_block_stop"})
	assertDeepEqual(t, "choices frame with usage events", steps[2], []string{"message_delta", "message_stop"})
	assertDeepEqual(t, "[DONE] events", steps[3], []string{})

	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "usage", delta["usage"], map[string]any{"input_tokens": 30.0, "output_tokens": 4.0})
}

func TestOpenAIStreamConverter_UsageBeforeFinishReasonLastOneWins(t *testing.T) {
	contentWithUsage := func(text string, promptTokens, completionTokens int) string {
		frame, _ := json.Marshal(map[string]any{
			"id": "c1",
			"choices": []any{map[string]any{
				"index":         0,
				"delta":         map[string]any{"content": text},
				"finish_reason": nil,
			}},
			"usage": map[string]any{"prompt_tokens": promptTokens, "completion_tokens": completionTokens},
		})
		return string(frame)
	}
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		contentWithUsage("PO", 7, 1),
		contentWithUsage("NG", 7, 2),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)
	// usage 已先到：finish_reason 帧立即收尾，不推迟
	assertDeepEqual(t, "finish_reason frame events", steps[2], []string{"content_block_stop", "message_delta", "message_stop"})

	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "usage", delta["usage"], map[string]any{"input_tokens": 7.0, "output_tokens": 2.0})
}

func TestOpenAIStreamConverter_FinishWithoutUsageClosesAtDone(t *testing.T) {
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)
	assertDeepEqual(t, "finish_reason frame events", steps[1], []string{"content_block_stop"})
	assertDeepEqual(t, "[DONE] events", steps[2], []string{"message_delta", "message_stop"})

	// 整个 payload 逐键相等：没有 usage 键
	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
	})
}

func TestOpenAIStreamConverter_FlushEmitsDeferredCloseOnce(t *testing.T) {
	conv := newOpenAIStreamConverter()
	_, all := feedOpenAIFrames(t, conv, openAIContentFrame("PONG"), openAIFinishFrame("stop", nil))

	flushed := parseOpenAIConverterEvents(t, conv.Flush())
	assertDeepEqual(t, "first Flush events", openAIEventNames(flushed), []string{"message_delta", "message_stop"})
	all = append(all, flushed...)
	if again := conv.Flush(); len(again) != 0 {
		t.Fatalf("second Flush must emit nothing, got %v", again)
	}

	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
	})
}

func TestOpenAIStreamConverter_FlushAfterUsageTailIsEmpty(t *testing.T) {
	conv := newOpenAIStreamConverter()
	steps, _ := feedOpenAIFrames(t, conv, openAIContentFrame("PONG"), openAIFinishFrame("stop", nil), openAIUsageTailFrame)
	// 正向对照：收尾确实已由 usage 尾帧发出，Flush 返回空不是因为什么都没发生
	assertDeepEqual(t, "usage tail frame events", steps[2], []string{"message_delta", "message_stop"})
	if events := conv.Flush(); len(events) != 0 {
		t.Fatalf("Flush after the usage tail closed the message must emit nothing, got %v", events)
	}
}

func TestOpenAIStreamConverter_FlushDoesNotFakeEndOfTruncatedStream(t *testing.T) {
	conv := newOpenAIStreamConverter()
	steps, _ := feedOpenAIFrames(t, conv, openAIContentFrame("PART"))
	// 正向对照：流确实开过块，「Flush 返回空」不是因为转换器什么都没做
	assertDeepEqual(t, "content frame events", steps[0], []string{"message_start", "content_block_start", "content_block_delta"})
	if events := conv.Flush(); len(events) != 0 {
		t.Fatalf("Flush must not fabricate an end for a stream that never delivered finish_reason, got %v", events)
	}
}

func TestOpenAIStreamConverter_FramesWithoutChoicesOrUsageEmitNothing(t *testing.T) {
	const gatewayFailedFrame = `{"type":"managed_model_stream_failed","message":""}`
	const idOnlyFrame = `{"id":"c1"}`
	const emptyChoicesNullUsage = `{"id":"c1","choices":[],"usage":null}`

	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		gatewayFailedFrame, // 流开头
		idOnlyFrame,
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		gatewayFailedFrame, // 推迟期间：不提前触发推迟中的收尾
		idOnlyFrame,
		emptyChoicesNullUsage, // usage: null 不是 usage 对象
		"[DONE]",
	)
	for _, i := range []int{0, 1, 4, 5, 6} {
		assertDeepEqual(t, fmt.Sprintf("frame %d events", i), steps[i], []string{})
	}
	assertDeepEqual(t, "finish_reason frame events", steps[3], []string{"content_block_stop"})
	assertDeepEqual(t, "[DONE] events", steps[7], []string{"message_delta", "message_stop"})

	delta := expectSingleMessageCloseAtEnd(t, all)
	if _, ok := delta["usage"]; ok {
		t.Fatalf("usage: null must not count as a usage object, message_delta = %v", delta)
	}
}

func TestOpenAIStreamConverter_CachedTokensNotMappedOrNetted(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		openAIUsageTailFrame,
		"[DONE]",
	)
	usage, ok := expectSingleMessageCloseAtEnd(t, all)["usage"].(map[string]any)
	if !ok {
		t.Fatal("message_delta must carry a usage object")
	}
	if _, has := usage["cache_read_input_tokens"]; has {
		t.Fatalf("cached_tokens must not be mapped, usage = %v", usage)
	}
	// 只有两个键，且 input_tokens 是 prompt_tokens 原值
	assertDeepEqual(t, "usage", usage, openAIUsageTailWant())
}

func TestOpenAIStreamConverter_AbsentOrUnusableCountsAreOmitted(t *testing.T) {
	cases := []struct {
		name  string
		usage string
		want  map[string]any
	}{
		{"prompt_tokens null", `{"prompt_tokens":null,"completion_tokens":16}`, map[string]any{"output_tokens": 16.0}},
		{"completion_tokens string", `{"prompt_tokens":12,"completion_tokens":"16"}`, map[string]any{"input_tokens": 12.0}},
		{"prompt_tokens beyond float64", `{"prompt_tokens":1e400,"completion_tokens":5}`, map[string]any{"output_tokens": 5.0}},
		// 带了 usage 对象但两个计数都缺席：仍算见过 usage，写出空对象
		{"both counts absent", `{"total_tokens":9}`, map[string]any{}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
				openAIContentFrame("PONG"),
				openAIFinishFrame("stop", nil),
				`{"choices":[],"usage":`+tc.usage+`}`,
				"[DONE]",
			)
			assertDeepEqual(t, "usage frame events", steps[2], []string{"message_delta", "message_stop"})
			delta := expectSingleMessageCloseAtEnd(t, all)
			assertDeepEqual(t, "usage", delta["usage"], tc.want)
		})
	}
}

// 正向对照：转换器不能沿用类型化的 OpenAIStreamChunk.Usage —— 它把 null 计数读成 0（与缺席、真 0 无法区分），
// 并且计数为字符串时整帧解码失败。openAIStreamFrame 按原始 JSON 读 usage 正是为此。
func TestOpenAIStreamFrame_TypedUsageCannotExpressAbsence(t *testing.T) {
	var nullCount OpenAIStreamChunk
	if err := json.Unmarshal([]byte(`{"choices":[],"usage":{"prompt_tokens":null,"completion_tokens":16}}`), &nullCount); err != nil {
		t.Fatalf("typed decode of a null count: %v", err)
	}
	if nullCount.Usage == nil || nullCount.Usage.PromptTokens != 0 {
		t.Fatalf("typed decode should read a null count as 0, got %#v", nullCount.Usage)
	}

	var stringCount OpenAIStreamChunk
	if err := json.Unmarshal([]byte(`{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":"16"}}`), &stringCount); err == nil {
		t.Fatal("typed decode unexpectedly accepted a string count")
	}
	if _, _, err := newOpenAIStreamConverter().Convert(`{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":"16"}}`); err != nil {
		t.Fatalf("converter must not fail the frame over an unusable count: %v", err)
	}
}

func TestOpenAIStreamConverter_NonObjectUsageIsNotUsage(t *testing.T) {
	for _, usage := range []string{`[13171,16]`, `13187`, `"13187"`, `true`} {
		t.Run(usage, func(t *testing.T) {
			steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
				openAIContentFrame("PONG"),
				openAIFinishFrame("stop", nil),
				`{"choices":[],"usage":`+usage+`}`,
				"[DONE]",
			)
			assertDeepEqual(t, "non-object usage frame events", steps[2], []string{})
			assertDeepEqual(t, "[DONE] events", steps[3], []string{"message_delta", "message_stop"})
			delta := expectSingleMessageCloseAtEnd(t, all)
			if _, ok := delta["usage"]; ok {
				t.Fatalf("non-object usage must not be written, message_delta = %v", delta)
			}
		})
	}
}

func TestOpenAIStreamConverter_OnlyFirstFinishReasonCounts(t *testing.T) {
	t.Run("second finish_reason while the close is deferred", func(t *testing.T) {
		steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
			openAIContentFrame("PONG"),
			openAIFinishFrame("length", nil),
			openAIFinishFrame("stop", nil),
			openAIUsageTailFrame,
			"[DONE]",
		)
		assertDeepEqual(t, "second finish_reason frame events", steps[2], []string{})
		if stops := assertOpenAIBlocksWellFormed(t, all); stops != 1 {
			t.Fatalf("content_block_stop count = %d, want 1", stops)
		}
		delta := expectSingleMessageCloseAtEnd(t, all)
		assertDeepEqual(t, "message_delta", delta, map[string]any{
			"type":  "message_delta",
			"delta": map[string]any{"stop_reason": "max_tokens"},
			"usage": openAIUsageTailWant(),
		})
	})

	t.Run("second finish_reason after the close", func(t *testing.T) {
		steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
			openAIContentFrame("PONG"),
			openAIFinishFrame("stop", map[string]any{"prompt_tokens": 5, "completion_tokens": 1}),
			openAIFinishFrame("length", nil),
			"[DONE]",
		)
		assertDeepEqual(t, "second finish_reason frame events", steps[2], []string{})
		if stops := assertOpenAIBlocksWellFormed(t, all); stops != 1 {
			t.Fatalf("content_block_stop count = %d, want 1", stops)
		}
		delta := expectSingleMessageCloseAtEnd(t, all)
		assertDeepEqual(t, "stop_reason", delta["delta"], map[string]any{"stop_reason": "end_turn"})
	})
}

// 移植自 TS 侧 test/openai-stream-converter.test.ts「上游只发 [DONE] 而无 finish_reason 时仍收口所有块」。
func TestOpenAIStreamConverter_DoneWithoutFinishReasonClosesBlocks(t *testing.T) {
	steps, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIToolCallFrame(0, "call_1", "f", `{"a":1}`),
		"[DONE]",
	)
	assertDeepEqual(t, "[DONE] events", steps[1], []string{"content_block_stop", "message_delta", "message_stop"})
	if stops := assertOpenAIBlocksWellFormed(t, all); stops != 1 {
		t.Fatalf("content_block_stop count = %d, want 1", stops)
	}
	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
	})
}

// 移植自 TS 侧 test/openai-stream-converter.test.ts「正向对照: 收到 finish_reason 后再来 [DONE] 不重复收口」。
func TestOpenAIStreamConverter_DoneAfterFinishReasonClosesOnce(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIToolCallFrame(0, "call_1", "f", `{"a":1}`),
		openAIFinishFrame("tool_calls", nil),
		"[DONE]",
	)
	if stops := assertOpenAIBlocksWellFormed(t, all); stops != 1 {
		t.Fatalf("content_block_stop count = %d, want 1", stops)
	}
	delta := expectSingleMessageCloseAtEnd(t, all)
	assertDeepEqual(t, "stop_reason", delta["delta"], map[string]any{"stop_reason": "tool_use"})
}

// 没有任何带 choices 的帧就 [DONE]：消息从未开始，不发收尾。
func TestOpenAIStreamConverter_DoneBeforeMessageStartEmitsNothing(t *testing.T) {
	steps, _ := feedOpenAIFrames(t, newOpenAIStreamConverter(), openAIUsageTailFrame, "[DONE]")
	assertDeepEqual(t, "usage-only frame events", steps[0], []string{})
	assertDeepEqual(t, "[DONE] events", steps[1], []string{})
}

// ---------------------------------------------------------------------------
// 驱动层：ChatMessagesStream 的 OpenAI 分支。EOF 收场只能在这一层验证 —— 流没有 [DONE] 就结束时，补发
// 推迟收尾的调用点在 chatMessagesStreamInternal 读循环结束处，转换器自己看不到 EOF。
// ---------------------------------------------------------------------------

type openAILineStreamResult struct {
	events []openAIParsedEvent
	err    error
	path   string
	body   map[string]any
}

// primeOpenAILineModelForTest 把一个 OpenAI 线模型塞进缓存。primeModelCacheForTest 固定写 anthropic 格式，
// 走不到 OpenAI 分支。
func primeOpenAILineModelForTest(c *Client, id string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.modelCache = append(c.modelCache, ManagedModel{
		ID:               id,
		ModelID:          id,
		Provider:         "zhipu",
		PreferredFormat:  "openai",
		SupportedFormats: []string{"openai"},
	})
	c.modelCacheTime = time.Now()
}

// runOpenAILineStream 起一个 httptest 服务端逐帧写出 data 行，经 ChatMessagesStream 收集调用方拿到的全部事件与错误。
// abortAfterFrames 为 true 时写完所有帧后以 http.ErrAbortHandler 中止连接：chunked 响应缺少终止块，客户端读到
// 非 EOF 的读错误 —— 用来区分「正常 EOF」与「读错误」两条退出路径。
func runOpenAILineStream(t *testing.T, frames []string, abortAfterFrames bool) openAILineStreamResult {
	t.Helper()

	var mu sync.Mutex
	var seenPath string
	var seenBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var body map[string]any
		_ = json.Unmarshal(raw, &body)
		mu.Lock()
		seenPath = r.URL.Path
		seenBody = body
		mu.Unlock()

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		for _, frame := range frames {
			if _, err := w.Write([]byte("data: " + frame + "\n\n")); err != nil {
				return
			}
			flusher.Flush()
		}
		if abortAfterFrames {
			panic(http.ErrAbortHandler)
		}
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
	streamErr := <-errCh

	mu.Lock()
	defer mu.Unlock()
	return openAILineStreamResult{
		events: parseOpenAIConverterEvents(t, received),
		err:    streamErr,
		path:   seenPath,
		body:   seenBody,
	}
}

// requireOpenAILineRequest 正向对照：请求确实走了 OpenAI 线（/chat 端点，请求体开了 include_usage），否则后面的
// 事件断言验证的就不是转换器。
func requireOpenAILineRequest(t *testing.T, res openAILineStreamResult) {
	t.Helper()
	if !strings.HasSuffix(res.path, "/chat") {
		t.Fatalf("request path = %q, want the OpenAI line /chat endpoint", res.path)
	}
	streamOptions, _ := res.body["stream_options"].(map[string]any)
	if streamOptions["include_usage"] != true {
		t.Fatalf("request stream_options = %v, want include_usage true", res.body["stream_options"])
	}
}

func TestChatMessagesStream_OpenAILine_UsageTailReachesConsumer(t *testing.T) {
	res := runOpenAILineStream(t, []string{
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		openAIUsageTailFrame,
		"[DONE]",
	}, false)
	requireOpenAILineRequest(t, res)
	if res.err != nil {
		t.Fatalf("unexpected stream error: %v", res.err)
	}
	delta := expectSingleMessageCloseAtEnd(t, res.events)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
		"usage": openAIUsageTailWant(),
	})
}

func TestChatMessagesStream_OpenAILine_EOFWithoutDoneFlushesDeferredClose(t *testing.T) {
	res := runOpenAILineStream(t, []string{
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
	}, false)
	requireOpenAILineRequest(t, res)
	if res.err != nil {
		t.Fatalf("unexpected stream error: %v", res.err)
	}
	delta := expectSingleMessageCloseAtEnd(t, res.events)
	assertDeepEqual(t, "message_delta", delta, map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": "end_turn"},
	})
}

func TestChatMessagesStream_OpenAILine_EOFAfterUsageTailDoesNotStopTwice(t *testing.T) {
	res := runOpenAILineStream(t, []string{
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
		openAIUsageTailFrame,
	}, false)
	requireOpenAILineRequest(t, res)
	if res.err != nil {
		t.Fatalf("unexpected stream error: %v", res.err)
	}
	delta := expectSingleMessageCloseAtEnd(t, res.events)
	assertDeepEqual(t, "usage", delta["usage"], openAIUsageTailWant())
}

func TestChatMessagesStream_OpenAILine_TruncatedStreamIsNotFakedAsComplete(t *testing.T) {
	res := runOpenAILineStream(t, []string{openAIContentFrame("PART")}, false)
	requireOpenAILineRequest(t, res)
	if res.err != nil {
		t.Fatalf("unexpected stream error: %v", res.err)
	}
	// 正向对照与断言合一：事件确实流过，且其中没有 message_delta / message_stop
	assertDeepEqual(t, "events", openAIEventNames(res.events), []string{"message_start", "content_block_start", "content_block_delta"})
}

func TestChatMessagesStream_OpenAILine_ReadErrorDoesNotFlush(t *testing.T) {
	// 与 EOFWithoutDoneFlushesDeferredClose 相同的帧，差别只在连接以读错误结束：不替它补发收尾，错误送进 errCh。
	res := runOpenAILineStream(t, []string{
		openAIContentFrame("PONG"),
		openAIFinishFrame("stop", nil),
	}, true)
	requireOpenAILineRequest(t, res)
	if res.err == nil {
		t.Fatal("an aborted connection must surface a read error on errCh")
	}
	t.Logf("read error surfaced on errCh: %v", res.err)
	assertDeepEqual(t, "events", openAIEventNames(res.events), []string{"message_start", "content_block_start", "content_block_delta", "content_block_stop"})
}

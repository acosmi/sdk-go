package acosmi

// [W-SDK-OPENAI-PARITY] 三份 SDK（TS / Go / Rust）共有缺陷的闸门。
//
// 与 adapter_openai_parity_test.go 的区别：那一份钉的是「Go 与 TS 参照不一致」，本份钉的是
// 「三份实现在同一批上游形态上给出同一个错误答案」—— 不是 parity 差异，因而必须三份一起修，
// 单改一份就是制造新的分歧。真源
// docs/audit/2026-09-17-SDK-OpenAI流式转换器与TS参照不一致-根因审计与实施方案.md §3.1 的 R-13
// 与 §5.5 的 PR-6。
//
// 四条形态与 Go 侧的实测状态：
//
//	C-1  choice 缺 delta          Go 天然容忍（Delta 是值类型，缺席即零值）；TS 修前抛 TypeError
//	C-2  非流式响应缺 usage       Go 天然容忍（Usage 是值类型，缺席即零值）；TS 修前抛 TypeError
//	C-3  text 先到、reasoning 后到 Go 与 TS **同样错**：两个 content_block_start 都落在 index 0，
//	                              thinking 块永不闭合 —— 本轮两侧一起修
//	C-4  非流式响应缺 choices      Go 天然容忍（Choices 是切片，len(nil) == 0）；TS 修前抛 TypeError
//
// C-1 / C-2 / C-4 三条的病根是同一个：wire 类型把「线上确实会缺席的键」声明成必填，消费处于是裸读。
// Go 因为切片与结构体的零值语义全部免疫，所以这三条在 Go 侧是「把既有的正确行为钉住防回潮」。
// 它们真正防的回潮有具体形状：把 Delta / Usage 改成指针（一个看起来很自然的「区分缺席与空」重构），
// Go 的自动解引用让读取处一个字都不用改、照常编译，然后在缺席的帧上 nil 解引用 panic —— 与 TS
// 修前的 TypeError 是同一个故障。
//
// 公共辅助（feedOpenAIFrames / assertOpenAIBlocksWellFormed / openAIBlockStarts /
// expectSingleMessageCloseAtEnd / openAIContentFrame / openAIReasoningFrame / openAIFinishFrame）
// 住在 adapter_openai_stream_usage_test.go 与 adapter_openai_parity_test.go，同包直接复用。

import (
	"encoding/json"
	"testing"
)

// openAIBlockStartIndexesByType 把 content_block_start 按 content_block.type 归类，值是出现顺序的 index 列表。
func openAIBlockStartIndexesByType(t *testing.T, events []openAIParsedEvent) map[string][]int {
	t.Helper()
	out := map[string][]int{}
	for _, start := range openAIBlockStarts(t, events) {
		kind, ok := start.block["type"].(string)
		if !ok {
			t.Fatalf("content_block has no string type: %v", start.block)
		}
		out[kind] = append(out[kind], start.index)
	}
	return out
}

// ---------------------------------------------------------------------------
// C-1：choice 缺 delta
// ---------------------------------------------------------------------------

// TestChoiceWithoutDeltaYieldsZeroEventsNotAStreamError 钉住「空心 choice 零事件通过」。
//
// 兼容实现会发 {"choices":[{"index":0}]} 这种只声明「第 0 路还在」而本帧无增量的帧。它必须
// 零事件、不报错、不终止流 —— 后续帧照常转换。
func TestChoiceWithoutDeltaYieldsZeroEventsNotAStreamError(t *testing.T) {
	// 载重断言。把 OpenAIStreamChoice.Delta 改成 *OpenAIStreamDelta（仍然编译）⇒ 第一帧 nil 解引用 panic。
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		`{"id":"c1","choices":[{"index":0}]}`,
		openAIContentFrame("hello"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)

	// 空心 choice 自身只贡献 message_start（首帧的固有产物），不产任何 content 事件。
	starts := 0
	for _, name := range openAIEventNames(all) {
		if name == "message_start" {
			starts++
		}
	}
	if starts != 1 {
		t.Fatalf("message_start 应恰好 1 个，got %d，事件序列 %v", starts, openAIEventNames(all))
	}

	// 后续帧不受影响：text 块完整开合，流恰好一个 message_stop。
	assertOpenAIBlocksWellFormed(t, all)
	assertDeepEqual(t, "block starts by type", openAIBlockStartIndexesByType(t, all), map[string][]int{"text": {0}})
	expectSingleMessageCloseAtEnd(t, all)
}

// TestChoiceWithEmptyDeltaObjectYieldsZeroEvents 是对照：delta 在场但为空对象时同样零事件。
//
// 独立用例，证明上一条钉的是「空 delta 语义」而不是「缺 delta 这一个字面形态」。Delta 改成指针的
// 篡改下，本条仍绿（delta 在场 ⇒ 指针非 nil），于是「容忍没了」与「转换器整个坏了」分得开。
func TestChoiceWithEmptyDeltaObjectYieldsZeroEvents(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		`{"id":"c1","choices":[{"index":0,"delta":{}}]}`,
		openAIContentFrame("hello"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)
	assertOpenAIBlocksWellFormed(t, all)
	assertDeepEqual(t, "block starts by type", openAIBlockStartIndexesByType(t, all), map[string][]int{"text": {0}})
	expectSingleMessageCloseAtEnd(t, all)
}

// ---------------------------------------------------------------------------
// C-2：非流式响应缺 usage
// ---------------------------------------------------------------------------

// openAIResponseWithoutUsage 是一个内容完整、但不带 usage 键的 OpenAI 同步响应。
const openAIResponseWithoutUsage = `{"id":"resp_1","object":"chat.completion","model":"some-model",` +
	`"choices":[{"index":0,"message":{"role":"assistant","content":"hello","reasoning_content":"thought",` +
	`"tool_calls":[{"id":"call_1","type":"function","function":{"name":"fn","arguments":"{}"}}]},` +
	`"finish_reason":"tool_calls"}]}`

// openAIResponseWithUsage 是同一响应补上 usage 的版本，用作「映射本身没坏」的正向对照。
const openAIResponseWithUsage = `{"id":"resp_1","object":"chat.completion","model":"some-model",` +
	`"choices":[{"index":0,"message":{"role":"assistant","content":"hello"},"finish_reason":"stop"}],` +
	`"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}`

// TestResponseWithoutUsageCountsAsZero 钉住「缺 usage ⇒ 计数按 0，其余照常转换」。
//
// 两条路径各钉一次：ParseResponse（ChatResponse）与 parseOpenAIResponseToAnthropic
// （AnthropicResponse）是两行各自独立的代码，只钉一处等于「非流式路径钉了一半」。
func TestResponseWithoutUsageCountsAsZero(t *testing.T) {
	// 载重断言。把 OpenAIChatResponse.Usage 改成 *OpenAIUsage（仍然编译）⇒ nil 解引用 panic。
	resp, err := (&OpenAIAdapter{}).ParseResponse([]byte(openAIResponseWithoutUsage))
	if err != nil {
		t.Fatalf("ParseResponse 不该报错，got %v", err)
	}
	assertDeepEqual(t, "ParseResponse usage", resp.Usage, ChatUsage{InputTokens: 0, OutputTokens: 0})
	// 「其余照常转换」不是顺带一说：它正是这条容忍的理由 —— 上游不计量不该让正文消失。
	if resp.StopReason != "tool_use" {
		t.Fatalf("ParseResponse stop_reason = %q，want tool_use", resp.StopReason)
	}
	assertDeepEqual(t, "ParseResponse content types", contentBlockTypes(resp.Content), []string{"thinking", "text", "tool_use"})

	anth, err := parseOpenAIResponseToAnthropic([]byte(openAIResponseWithoutUsage))
	if err != nil {
		t.Fatalf("parseOpenAIResponseToAnthropic 不该报错，got %v", err)
	}
	if anth.Usage.InputTokens != 0 || anth.Usage.OutputTokens != 0 {
		t.Fatalf("parseOpenAIResponseToAnthropic usage = %+v，want 两个计数都是 0", anth.Usage)
	}
	if anth.StopReason != "tool_use" {
		t.Fatalf("parseOpenAIResponseToAnthropic stop_reason = %q，want tool_use", anth.StopReason)
	}
	assertDeepEqual(t, "parseOpenAIResponseToAnthropic content types", anthropicBlockTypes(anth.Content), []string{"thinking", "text", "tool_use"})
}

// TestResponseWithUsageCarriesRealCounts 是正向对照：usage 在场时两条路径都原样搬运计数。
//
// 独立用例。载重断言被篡改打红时本条必须仍绿 —— 否则无从分辨「容忍没生效」与「映射整个坏掉」。
func TestResponseWithUsageCarriesRealCounts(t *testing.T) {
	resp, err := (&OpenAIAdapter{}).ParseResponse([]byte(openAIResponseWithUsage))
	if err != nil {
		t.Fatalf("ParseResponse 不该报错，got %v", err)
	}
	assertDeepEqual(t, "ParseResponse usage", resp.Usage, ChatUsage{InputTokens: 11, OutputTokens: 7})

	anth, err := parseOpenAIResponseToAnthropic([]byte(openAIResponseWithUsage))
	if err != nil {
		t.Fatalf("parseOpenAIResponseToAnthropic 不该报错，got %v", err)
	}
	if anth.Usage.InputTokens != 11 || anth.Usage.OutputTokens != 7 {
		t.Fatalf("parseOpenAIResponseToAnthropic usage = %+v，want 11 / 7", anth.Usage)
	}
}

func contentBlockTypes(blocks []ChatContentBlock) []string {
	out := make([]string, 0, len(blocks))
	for _, b := range blocks {
		out = append(out, b.Type)
	}
	return out
}

func anthropicBlockTypes(blocks []AnthropicContentBlock) []string {
	out := make([]string, 0, len(blocks))
	for _, b := range blocks {
		out = append(out, b.Type)
	}
	return out
}

// ---------------------------------------------------------------------------
// C-4：非流式响应缺 choices
// ---------------------------------------------------------------------------

// openAIResponseWithoutChoices 是一个不带 choices 键的同步响应。刻意带上 usage：「其余字段照常转换」
// 正是这条容忍的理由 —— 裸读 choices 会把已经到手的 id / model / usage 一起丢掉。
const openAIResponseWithoutChoices = `{"id":"resp_1","object":"chat.completion","model":"some-model",` +
	`"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}`

// openAIResponseWithChoices 是同一响应补上 choices 的版本，用作「内容块照常产出」的正向对照。
const openAIResponseWithChoices = `{"id":"resp_1","object":"chat.completion","model":"some-model",` +
	`"choices":[{"index":0,"message":{"role":"assistant","content":"hello","reasoning_content":"thought",` +
	`"tool_calls":[{"id":"call_1","type":"function","function":{"name":"fn","arguments":"{}"}}]},` +
	`"finish_reason":"tool_calls"}],` +
	`"usage":{"prompt_tokens":11,"completion_tokens":7,"total_tokens":18}}`

// TestResponseWithoutChoicesYieldsNoContentBlocks 钉住「缺 choices ⇒ 零内容块，其余照常转换」。
//
// Go 侧天然容忍（Choices 是切片，缺席即 nil，len(nil) == 0），本条是把这个既有的正确行为钉住防回潮。
// 它真正防的回潮有具体形状：把 Choices 换成别的表示（数组指针、自定义 UnmarshalJSON 里对缺席报错），
// 于是缺 choices 的响应从「零内容块」变成 panic 或整条错误 —— 与 TS 修前的 TypeError 是同一个故障。
func TestResponseWithoutChoicesYieldsNoContentBlocks(t *testing.T) {
	// 载重断言（两条路径各一次）。
	resp, err := (&OpenAIAdapter{}).ParseResponse([]byte(openAIResponseWithoutChoices))
	if err != nil {
		t.Fatalf("ParseResponse 不该报错，got %v", err)
	}
	if len(resp.Content) != 0 {
		t.Fatalf("ParseResponse content = %+v，want 零内容块", resp.Content)
	}
	// StopReason 保持零值空串：没有 choice 就没有 finish_reason 可映射，不能伪造一个 end_turn。
	if resp.StopReason != "" {
		t.Fatalf("ParseResponse stop_reason = %q，want 空串", resp.StopReason)
	}
	// 「其余照常转换」—— 这几个字段正是裸读 choices 时会被一起丢掉的东西。
	if resp.ID != "resp_1" || resp.Model != "some-model" {
		t.Fatalf("ParseResponse id / model = %q / %q，want resp_1 / some-model", resp.ID, resp.Model)
	}
	assertDeepEqual(t, "ParseResponse usage", resp.Usage, ChatUsage{InputTokens: 11, OutputTokens: 7})

	anth, err := parseOpenAIResponseToAnthropic([]byte(openAIResponseWithoutChoices))
	if err != nil {
		t.Fatalf("parseOpenAIResponseToAnthropic 不该报错，got %v", err)
	}
	if len(anth.Content) != 0 {
		t.Fatalf("parseOpenAIResponseToAnthropic content = %+v，want 零内容块", anth.Content)
	}
	if anth.StopReason != "" {
		t.Fatalf("parseOpenAIResponseToAnthropic stop_reason = %q，want 空串", anth.StopReason)
	}
	if anth.ID != "resp_1" || anth.Model != "some-model" {
		t.Fatalf("parseOpenAIResponseToAnthropic id / model = %q / %q，want resp_1 / some-model", anth.ID, anth.Model)
	}
	if anth.Usage.InputTokens != 11 || anth.Usage.OutputTokens != 7 {
		t.Fatalf("parseOpenAIResponseToAnthropic usage = %+v，want 11 / 7", anth.Usage)
	}
}

// TestResponseWithChoicesProducesContentBlocks 是正向对照：choices 在场时两条路径都照常产出内容块。
//
// 独立用例。载重断言被篡改打红时本条必须仍绿 —— 否则无从分辨「容忍没生效」与「转换整个坏掉」。
func TestResponseWithChoicesProducesContentBlocks(t *testing.T) {
	resp, err := (&OpenAIAdapter{}).ParseResponse([]byte(openAIResponseWithChoices))
	if err != nil {
		t.Fatalf("ParseResponse 不该报错，got %v", err)
	}
	assertDeepEqual(t, "ParseResponse content types", contentBlockTypes(resp.Content),
		[]string{"thinking", "text", "tool_use"})
	if resp.StopReason != "tool_use" {
		t.Fatalf("ParseResponse stop_reason = %q，want tool_use", resp.StopReason)
	}

	anth, err := parseOpenAIResponseToAnthropic([]byte(openAIResponseWithChoices))
	if err != nil {
		t.Fatalf("parseOpenAIResponseToAnthropic 不该报错，got %v", err)
	}
	assertDeepEqual(t, "parseOpenAIResponseToAnthropic content types", anthropicBlockTypes(anth.Content),
		[]string{"thinking", "text", "tool_use"})
	if anth.StopReason != "tool_use" {
		t.Fatalf("parseOpenAIResponseToAnthropic stop_reason = %q，want tool_use", anth.StopReason)
	}
}

// ---------------------------------------------------------------------------
// C-3：text 先到、reasoning_content 后到
// ---------------------------------------------------------------------------

// TestTextThenReasoningTakeDistinctIndexes 钉住「text → thinking 两个块占不同 index 且各自闭合」。
//
// 修前 thinking 分支既不关仍打开的 text 块也不递增 blockIndex：两个 content_block_start 都落在
// index 0，而 closeContentBlocks 的 `textStarted / else if thinking` 只关得掉 text —— thinking 块
// 永不闭合。这与 G-5（thinking → tool_calls）是同一条不变量的另一半：三个分支必须两两互关。
func TestTextThenReasoningTakeDistinctIndexes(t *testing.T) {
	// 载重断言。删掉 thinking 分支里新增的「关 text 块并递增」⇒ assertOpenAIBlocksWellFormed
	// 在第二个 start 上就 Fatal（index 0 已打开却又 start）。
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("ANSWER"),
		openAIReasoningFrame("THOUGHT"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)

	assertOpenAIBlocksWellFormed(t, all)
	assertDeepEqual(t, "block starts by type", openAIBlockStartIndexesByType(t, all),
		map[string][]int{"text": {0}, "thinking": {1}})
	expectSingleMessageCloseAtEnd(t, all)
}

// TestTextThenReasoningThenTextOpensAThirdBlock 钉住第二段正文另开新块，而不是回填已关闭的 index。
func TestTextThenReasoningThenTextOpensAThirdBlock(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("A"),
		openAIReasoningFrame("T"),
		openAIContentFrame("B"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)

	assertOpenAIBlocksWellFormed(t, all)
	assertDeepEqual(t, "block starts by type", openAIBlockStartIndexesByType(t, all),
		map[string][]int{"text": {0, 2}, "thinking": {1}})
}

// TestReasoningThenTextTakeDistinctIndexes 是对照：thinking 先到那一侧的既有顺序不受影响。
//
// 独立用例。thinking 先到时 textStarted 恒为 false，新增的关块分支结构上取不到 —— 这条在 C-3
// 篡改下仍绿，证明上面两条钉的是 text 先到那一支，而不是「随便什么顺序都过」。
func TestReasoningThenTextTakeDistinctIndexes(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIReasoningFrame("THOUGHT"),
		openAIContentFrame("ANSWER"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)

	assertOpenAIBlocksWellFormed(t, all)
	assertDeepEqual(t, "block starts by type", openAIBlockStartIndexesByType(t, all),
		map[string][]int{"thinking": {0}, "text": {1}})
}

// TestTextThenReasoningThinkingDeltaTargetsItsOwnBlock 钉住 thinking_delta 打在 thinking 自己的块上。
//
// assertOpenAIBlocksWellFormed 已经校验「delta 指向打开中的 index」，这条再把「是哪一个 index」
// 说死：修前 thinking 与 text 撞在 index 0 上时，这条断言同样会红，但红的是「值不对」而不是
// 「块没配对」—— 两种红各自指向不同的半边，一起看才说得清发生了什么。
func TestTextThenReasoningThinkingDeltaTargetsItsOwnBlock(t *testing.T) {
	_, all := feedOpenAIFrames(t, newOpenAIStreamConverter(),
		openAIContentFrame("ANSWER"),
		openAIReasoningFrame("THOUGHT"),
		openAIFinishFrame("stop", nil),
		"[DONE]",
	)

	var thinkingIdx, textIdx = -1, -1
	for _, ev := range all {
		if ev.name != "content_block_delta" {
			continue
		}
		delta, _ := ev.payload["delta"].(map[string]any)
		raw, ok := ev.payload["index"].(float64)
		if !ok {
			t.Fatalf("content_block_delta has no numeric index: %v", ev.payload)
		}
		switch delta["type"] {
		case "thinking_delta":
			thinkingIdx = int(raw)
		case "text_delta":
			textIdx = int(raw)
		}
	}
	if textIdx != 0 || thinkingIdx != 1 {
		names, _ := json.Marshal(openAIEventNames(all))
		t.Fatalf("text_delta index = %d（want 0）、thinking_delta index = %d（want 1）；事件序列 %s",
			textIdx, thinkingIdx, names)
	}
}

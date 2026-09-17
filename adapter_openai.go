// adapter_openai.go — OpenAI 兼容格式 adapter
//
// 用于所有非 Anthropic 厂商（DeepSeek、DashScope、Zhipu、Moonshot、VolcEngine 等）
// SDK 只做格式转换，厂商特定参数由 Nexus Gateway per-provider adapter 处理
//
// 关键区别：
//   - 不注入 Anthropic betas
//   - 端点后缀为 /chat（非 /anthropic）
//   - 流式使用 [DONE] 标记结束（非 message_stop）
//   - 响应为 OpenAI choices 格式

package acosmi

import (
	"encoding/json"
	"fmt"
)

// OpenAIAdapter 实现 ProviderAdapter，用于所有非 Anthropic 厂商
type OpenAIAdapter struct{}

func (a *OpenAIAdapter) Format() ProviderFormat { return FormatOpenAI }
func (a *OpenAIAdapter) EndpointSuffix() string { return "/chat" }

// resolveOpenAIReasoningEffort 把 Anthropic 心智模型的 Thinking/Effort
// 翻译成 OpenAI `reasoning_effort` 字段值。返回空串表示不设置。
func resolveOpenAIReasoningEffort(req *ChatRequest, supportsMax ...bool) string {
	maxEffort := "high"
	if len(supportsMax) > 0 && supportsMax[0] {
		maxEffort = "max"
	}
	// Effort 优先级最高, 因为它本身就是通用级别语义
	if req.Effort != nil && req.Effort.Level != "" {
		switch req.Effort.Level {
		case "low", "medium", "high", "xhigh":
			return req.Effort.Level
		case "max":
			// OpenAI 无 max 级别, 等价最深 = high
			return maxEffort
		}
	}
	// Thinking.Level 次之
	if req.Thinking != nil {
		switch req.Thinking.Level {
		case ThinkingLow, "medium", "xhigh":
			return req.Thinking.Level
		case ThinkingHigh:
			return "high"
		case ThinkingMax:
			return maxEffort
		case ThinkingOff:
			return ""
		}
	}
	return ""
}

// resolveOpenAIResponseFormat 把 OutputConfig 翻译成 OpenAI response_format。
// 返回 nil 表示不设置。
func resolveOpenAIResponseFormat(req *ChatRequest) map[string]any {
	if req.OutputConfig == nil {
		return nil
	}
	switch req.OutputConfig.Format {
	case "json_schema":
		// OpenAI schema 形态: {type:"json_schema", json_schema:{schema:{...},strict:true}}
		js := map[string]any{}
		if req.OutputConfig.Schema != nil {
			js["schema"] = req.OutputConfig.Schema
		}
		// strict 默认开, 与 json_schema 模式语义一致
		js["strict"] = true
		return map[string]any{
			"type":        "json_schema",
			"json_schema": js,
		}
	case "json_object":
		return map[string]any{"type": "json_object"}
	case "":
		return nil
	default:
		// 未知 format, 原样透传, 交 Gateway 处理
		return map[string]any{"type": req.OutputConfig.Format}
	}
}

// BuildRequestBody 构建 OpenAI 兼容格式请求体
// 不注入 Anthropic betas，扩展字段（thinking/effort/speed）以通用 JSON 传递
func (a *OpenAIAdapter) BuildRequestBody(caps ModelCapabilities, req *ChatRequest) (map[string]any, error) {
	body := make(map[string]any)

	// ── 消息: 直接透传（Gateway 负责最终转换）──
	if req.RawMessages != nil {
		body["messages"] = req.RawMessages
	} else if len(req.Messages) > 0 {
		body["messages"] = req.Messages
	}

	body["stream"] = req.Stream
	if req.MaxTokens > 0 {
		body["max_tokens"] = req.MaxTokens
	}

	// ── System prompt: 透传给 Gateway ──
	if req.System != nil {
		body["system"] = req.System
	}

	// ── Temperature ──
	if req.Temperature != nil {
		body["temperature"] = *req.Temperature
	}

	// ── Tools: 透传原始格式，Gateway adapter 负责格式转换 ──
	if req.Tools != nil {
		body["tools"] = req.Tools
	}

	// ── 扩展字段 (v0.13.0: 按 OpenAI wire format 直接翻译) ──

	// Thinking / Effort → reasoning_effort
	// OpenAI 系只有顶层 `reasoning_effort: "low"|"medium"|"high"`, 无 thinking block;
	// 能接收到 reasoning_content (GLM/DeepSeek) 作为响应, 但请求侧只能控制级别。
	//
	// 翻译优先级:
	//   req.Effort.Level 非空  → 直接用 (低/中/高)
	//   req.Thinking.Level 非空 → ThinkingOff=不设; ThinkingHigh=high; ThinkingMax=high
	//                              (OpenAI 无 "max" 级别, 落到 high 等价最深)
	//   旧代码已手工设的 thinking 字段 → 保留 passthrough (ExtraBody 或调用方自设)
	if eff := resolveOpenAIReasoningEffort(req, caps.SupportsMaxEffort); eff != "" {
		body["reasoning_effort"] = eff
	}
	if caps.SupportsThinking && req.Thinking != nil && req.Thinking.Level == ThinkingOff {
		body["thinking"] = map[string]any{"type": "disabled"}
	}

	if req.Speed != "" {
		body["speed"] = req.Speed
	}

	// OutputConfig → response_format
	// Anthropic 心智模型通过 system prompt + prefill 实现 JSON 模式;
	// OpenAI 有顶层 response_format, SDK 直接翻译。
	if rf := resolveOpenAIResponseFormat(req); rf != nil {
		body["response_format"] = rf
	}

	if req.Metadata != nil {
		body["metadata"] = req.Metadata
	}

	// parallel_tool_calls 是 OpenAI 原生字段, 无歧义直接写。
	if req.ParallelToolCalls != nil {
		body["parallel_tool_calls"] = *req.ParallelToolCalls
	}

	// ── 不注入 Anthropic Betas ──
	// OpenAI 格式不使用 anthropic-beta header

	// ── 透传 ExtraBody ──
	for k, v := range req.ExtraBody {
		body[k] = v
	}

	// ── v1.6.0: EndUserID → 顶层 body["user_id"] (OpenAI wire 形态) ──
	// 优先级最高: 在 ExtraBody 之后写入, 即便 caller 通过 ExtraBody["user_id"] 自填,
	// 显式 EndUserID 仍胜出 (单一真相, 避免双写歧义)。
	// 网关 sanitizer 仍会做最终校验与权限决断, 此处仅负责字段位置正确。
	if req.EndUserID != "" {
		body["user_id"] = req.EndUserID
	}

	// ── 流式选项 ──
	if req.Stream {
		body["stream_options"] = map[string]any{
			"include_usage": true,
		}
	}

	return body, nil
}

// ParseResponse 解析 OpenAI 格式同步响应为 ChatResponse
// 兼容 APIResponse 包装 {"code":0,"data":{...}} 和裸 OpenAI JSON 两种格式
func (a *OpenAIAdapter) ParseResponse(body []byte) (*ChatResponse, error) {
	// 尝试 APIResponse 包装
	var wrapper struct {
		Code    int             `json:"code"`
		Message string          `json:"message"`
		Data    json.RawMessage `json:"data"`
	}
	raw := body
	if json.Unmarshal(body, &wrapper) == nil && len(wrapper.Data) > 0 && string(wrapper.Data) != "null" {
		if wrapper.Code != 0 {
			return nil, &BusinessError{Code: wrapper.Code, Message: wrapper.Message}
		}
		raw = wrapper.Data
	}

	var oaiResp OpenAIChatResponse
	if err := json.Unmarshal(raw, &oaiResp); err != nil {
		return nil, fmt.Errorf("decode openai response: %w", err)
	}

	return convertOpenAIToChatResponse(&oaiResp)
}

// convertOpenAIToChatResponse 将 OpenAI 同步响应转换为 ChatResponse
func convertOpenAIToChatResponse(oai *OpenAIChatResponse) (*ChatResponse, error) {
	resp := &ChatResponse{
		ID:    oai.ID,
		Type:  "message",
		Model: oai.Model,
		Role:  "assistant",
		Usage: ChatUsage{
			InputTokens:  oai.Usage.PromptTokens,
			OutputTokens: oai.Usage.CompletionTokens,
		},
		TokenRemaining:         -1,
		CallRemaining:          -1,
		ModelTokenRemaining:    -1,
		ModelTokenRemainingETU: -1,
	}

	if len(oai.Choices) > 0 {
		choice := oai.Choices[0]

		// finish_reason 映射
		switch choice.FinishReason {
		case "stop":
			resp.StopReason = "end_turn"
		case "tool_calls":
			resp.StopReason = "tool_use"
		case "length":
			resp.StopReason = "max_tokens"
		default:
			resp.StopReason = choice.FinishReason
		}

		// thinking content → thinking block
		if choice.Message.ReasoningContent != "" {
			resp.Content = append(resp.Content, ChatContentBlock{
				Type:     "thinking",
				Thinking: choice.Message.ReasoningContent,
			})
		}

		// text content → text block
		if choice.Message.Content != "" {
			resp.Content = append(resp.Content, ChatContentBlock{
				Type: "text",
				Text: choice.Message.Content,
			})
		}

		// tool_calls → tool_use blocks
		for _, tc := range choice.Message.ToolCalls {
			resp.Content = append(resp.Content, ChatContentBlock{
				Type:  "tool_use",
				ID:    tc.ID,
				Name:  tc.Function.Name,
				Input: json.RawMessage(tc.Function.Arguments),
			})
		}
	}

	return resp, nil
}

// ParseStreamLine 解析 OpenAI SSE 行
// [DONE] 标记流结束
func (a *OpenAIAdapter) ParseStreamLine(eventType, data string) (StreamEvent, bool, error) {
	if data == "[DONE]" {
		return StreamEvent{}, true, nil
	}

	var chunk OpenAIStreamChunk
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return StreamEvent{}, false, fmt.Errorf("parse openai stream chunk: %w", err)
	}

	return StreamEvent{Event: eventType, Data: data}, false, nil
}

// ---------------------------------------------------------------------------
// OpenAI → Anthropic 响应转换（供 ChatMessages 使用）
// ---------------------------------------------------------------------------

// parseOpenAIResponseToAnthropic 解析 OpenAI 格式响应并转换为 AnthropicResponse
// 用于 chatMessagesOpenAI 方法，使 Hub 层无需感知 provider 差异
func parseOpenAIResponseToAnthropic(raw json.RawMessage) (*AnthropicResponse, error) {
	// 尝试 APIResponse 包装
	var wrapper struct {
		Code    int             `json:"code"`
		Message string          `json:"message"`
		Data    json.RawMessage `json:"data"`
	}
	data := []byte(raw)
	if json.Unmarshal(data, &wrapper) == nil && len(wrapper.Data) > 0 && string(wrapper.Data) != "null" {
		if wrapper.Code != 0 {
			return nil, &BusinessError{Code: wrapper.Code, Message: wrapper.Message}
		}
		data = wrapper.Data
	}

	var oaiResp OpenAIChatResponse
	if err := json.Unmarshal(data, &oaiResp); err != nil {
		return nil, fmt.Errorf("decode openai response: %w", err)
	}

	resp := &AnthropicResponse{
		ID:    oaiResp.ID,
		Type:  "message",
		Role:  "assistant",
		Model: oaiResp.Model,
		Usage: AnthropicUsage{
			InputTokens:  oaiResp.Usage.PromptTokens,
			OutputTokens: oaiResp.Usage.CompletionTokens,
		},
	}

	if len(oaiResp.Choices) > 0 {
		choice := oaiResp.Choices[0]

		switch choice.FinishReason {
		case "stop":
			resp.StopReason = "end_turn"
		case "tool_calls":
			resp.StopReason = "tool_use"
		case "length":
			resp.StopReason = "max_tokens"
		default:
			resp.StopReason = choice.FinishReason
		}

		// thinking → thinking block
		if choice.Message.ReasoningContent != "" {
			resp.Content = append(resp.Content, AnthropicContentBlock{
				Type:     "thinking",
				Thinking: choice.Message.ReasoningContent,
			})
		}

		// text → text block
		if choice.Message.Content != "" {
			resp.Content = append(resp.Content, AnthropicContentBlock{
				Type: "text",
				Text: choice.Message.Content,
			})
		}

		// tool_calls → tool_use blocks
		for _, tc := range choice.Message.ToolCalls {
			resp.Content = append(resp.Content, AnthropicContentBlock{
				Type:  "tool_use",
				ID:    tc.ID,
				Name:  tc.Function.Name,
				Input: json.RawMessage(tc.Function.Arguments),
			})
		}
	}

	return resp, nil
}

// ---------------------------------------------------------------------------
// OpenAI SSE → Anthropic 事件转换器（供 chatMessagesStreamInternal 使用）
// ---------------------------------------------------------------------------

// openAIStreamFrame 是转换器实际解码的帧形态：字段与 OpenAIStreamChunk 相同，唯独 usage 按原始 JSON 读。
//
// [W-QUAD-CHAIN-20260914] 外层 Usage 与嵌入的 OpenAIStreamChunk.Usage 同名，encoding/json 按
// 「浅层字段优先」只填外层，嵌入的那个恒为 nil。不直接用类型化的 *OpenAIUsage，是因为它的计数是 int：
// 缺席的键与 0 无法区分，计数为 null 时同样读成 0，计数不是整数时整帧解码失败。读取规则见
// readOpenAIStreamUsage。
type openAIStreamFrame struct {
	OpenAIStreamChunk
	Usage json.RawMessage `json:"usage"`
}

// readOpenAIStreamUsage 读出一帧上的 usage 对象，搬成收尾 message_delta 的 usage 形态。
//
// [W-QUAD-CHAIN-20260914] 与 TS 侧 adapters/openai.ts 的 readStreamUsage 规则相同。字段映射与同文件
// 非流式路径（convertOpenAIToChatResponse / parseOpenAIResponseToAnthropic）一致，只搬
// prompt_tokens → input_tokens、completion_tokens → output_tokens。cached_tokens、reasoning_tokens
// 等明细不映射，也不做 prompt_tokens 减 cached 之类的净额换算 —— usage 的语义归一只在网关，SDK 只做
// 格式搬运。某个计数缺席、为 null、不是 JSON 数字或超出 float64 范围（TS 侧的「不是有限数」）时不写
// 对应键：缺席不是 0。
//
// 帧上没有 usage 对象（键缺失 / null / 非对象）返回 nil。带了 usage 对象但两个计数都不可用时返回空 map，
// 调用方据此区分「这帧没带 usage」与「带了 usage 但计数缺席」，后者仍算见过 usage。
func readOpenAIStreamUsage(raw json.RawMessage) map[string]any {
	if len(raw) == 0 {
		return nil
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(raw, &fields); err != nil || fields == nil {
		// 数组 / 数字 / 字符串解不进 map 而报错；null 解码成功但 map 仍为 nil。两者都不是 usage 对象。
		return nil
	}
	usage := make(map[string]any, 2)
	if n, ok := readOpenAIStreamUsageCount(fields["prompt_tokens"]); ok {
		usage["input_tokens"] = n
	}
	if n, ok := readOpenAIStreamUsageCount(fields["completion_tokens"]); ok {
		usage["output_tokens"] = n
	}
	return usage
}

// readOpenAIStreamUsageCount 把 usage 里的一个计数解成数值；缺席、null、非数字或超出 float64 范围时返回 false。
func readOpenAIStreamUsageCount(raw json.RawMessage) (float64, bool) {
	if len(raw) == 0 {
		return 0, false
	}
	var value any
	if err := json.Unmarshal(raw, &value); err != nil {
		return 0, false
	}
	n, ok := value.(float64)
	return n, ok
}

// openAIStreamConverter 将 OpenAI SSE chunks 转换为 Anthropic 兼容的 StreamEvent
// 有状态：跨 chunk 追踪 block 索引
type openAIStreamConverter struct {
	messageStarted  bool
	thinkingStarted bool
	thinkingStopped bool
	textStarted     bool
	toolBlockIndex  map[int]int // OpenAI tool_call index → Anthropic block index
	blockIndex      int

	// blocksClosed 表示已为仍打开的块发出 content_block_stop。与 messageClosed 分开记：块在 finish_reason
	// 帧上就关，message_delta / message_stop 却可能推迟到之后的帧。
	blocksClosed bool
	// messageClosed 表示已发出 message_delta + message_stop。finish_reason 帧、usage 帧、[DONE] 与 Flush
	// 都可能收尾，靠它保证整条流恰好一个 message_stop。
	messageClosed bool
	// pendingStopReason [W-QUAD-CHAIN-20260914] 是 finish_reason 已到、但 message_delta / message_stop 因等待
	// usage 而推迟时记下的 stop_reason。空串表示没有推迟中的收尾（stop_reason 映射结果恒非空）。
	pendingStopReason string
	// usage [W-QUAD-CHAIN-20260914] 是最近一次带 usage 对象的帧搬出的 usage（后到覆盖先到）。整条流从未出现
	// usage 对象时为 nil，收尾 message_delta 据此不写 usage 键。
	usage map[string]any
}

func newOpenAIStreamConverter() *openAIStreamConverter {
	return &openAIStreamConverter{
		toolBlockIndex: make(map[int]int),
	}
}

// closeContentBlocks 关闭仍打开的 text / thinking / tool 块，整条流只关一次。
//
// [W-QUAD-CHAIN-20260914] 对应 TS 侧 OpenAIStreamConverter.closeContentBlocks。此前关块与
// message_delta / message_stop 在 finish_reason 分支里同一时刻发出；usage 尾帧要求收尾推迟，于是拆成
// 本方法与 emitMessageEnd 两段，各自防重。本方法发出的 content_block_stop 与拆分前 finish_reason 分支逐条相同。
func (c *openAIStreamConverter) closeContentBlocks(events []StreamEvent) []StreamEvent {
	if c.blocksClosed {
		return events
	}
	c.blocksClosed = true

	if c.textStarted {
		stopJSON, _ := json.Marshal(map[string]any{
			"type": "content_block_stop", "index": c.blockIndex,
		})
		events = append(events, StreamEvent{Event: "content_block_stop", Data: string(stopJSON)})
	} else if c.thinkingStarted && !c.thinkingStopped {
		stopJSON, _ := json.Marshal(map[string]any{
			"type": "content_block_stop", "index": c.blockIndex,
		})
		events = append(events, StreamEvent{Event: "content_block_stop", Data: string(stopJSON)})
	}
	// 关闭 tool blocks
	for _, idx := range c.toolBlockIndex {
		stopJSON, _ := json.Marshal(map[string]any{
			"type": "content_block_stop", "index": idx,
		})
		events = append(events, StreamEvent{Event: "content_block_stop", Data: string(stopJSON)})
	}
	return events
}

// emitMessageEnd 发出 message_delta + message_stop，整条流只发一次；同时清掉推迟中的收尾。
//
// [W-QUAD-CHAIN-20260914] 对应 TS 侧 OpenAIStreamConverter.emitMessageEnd。见过 usage 对象就把它放进
// message_delta：usage 必须出现在唯一的 message_stop 之前，message_stop 之后下游已无处安放用量。整条流
// 从未出现 usage 对象时不写 usage 键 —— 缺席表示「上游没给」，不是 0。
func (c *openAIStreamConverter) emitMessageEnd(events []StreamEvent, stopReason string) []StreamEvent {
	if c.messageClosed {
		return events
	}
	c.messageClosed = true
	c.pendingStopReason = ""

	messageDelta := map[string]any{
		"type":  "message_delta",
		"delta": map[string]any{"stop_reason": stopReason},
	}
	if c.usage != nil {
		messageDelta["usage"] = c.usage
	}
	deltaJSON, _ := json.Marshal(messageDelta)
	events = append(events, StreamEvent{Event: "message_delta", Data: string(deltaJSON)})

	stopJSON, _ := json.Marshal(map[string]any{"type": "message_stop"})
	events = append(events, StreamEvent{Event: "message_stop", Data: string(stopJSON)})
	return events
}

// Flush 在流没有 [DONE] 就结束（EOF）时，由驱动方在读循环结束后调用一次。
//
// [W-QUAD-CHAIN-20260914] 对应 TS 侧 OpenAIStreamConverter.flush。只补发「finish_reason 已到、仅因等待
// usage 而推迟」的 message_delta + message_stop。从未收到 finish_reason 的流是被截断的流，这里刻意不替它
// 伪造正常结束 —— 一个 end_turn 的 message_stop 会把被截断的回答当成完整回答交给下游。已经收尾（usage 帧、
// [DONE] 或上一次 Flush）后再调用返回空，不会发出第二个 message_stop。读错误结束的流不调用本方法，见
// chatMessagesStreamInternal。
func (c *openAIStreamConverter) Flush() []StreamEvent {
	var events []StreamEvent
	if c.pendingStopReason != "" {
		events = c.emitMessageEnd(events, c.pendingStopReason)
	}
	return events
}

// Convert 将一行 OpenAI SSE data 转换为零或多个 Anthropic 格式 StreamEvent
// 返回 (events, done, error)
func (c *openAIStreamConverter) Convert(data string) ([]StreamEvent, bool, error) {
	if data == "[DONE]" {
		var events []StreamEvent
		if c.pendingStopReason != "" {
			// [W-QUAD-CHAIN-20260914] finish_reason 已到而 usage 始终没来：流已声明结束，推迟的收尾不能再等
			// （块已在 finish_reason 帧上关过）。
			events = c.emitMessageEnd(events, c.pendingStopReason)
		} else if c.messageStarted {
			// 上游在 [DONE] 之前没发 finish_reason（部分兼容实现、被中断的流）：关块并以 end_turn 收尾，
			// 否则已打开的块永不闭合、下游收不到 message_stop。已经收尾的流在两个方法里各自防重，不会重复发出。
			events = c.closeContentBlocks(events)
			events = c.emitMessageEnd(events, "end_turn")
		}
		return events, true, nil
	}

	var chunk openAIStreamFrame
	if err := json.Unmarshal([]byte(data), &chunk); err != nil {
		return nil, false, fmt.Errorf("parse openai stream chunk: %w", err)
	}

	var events []StreamEvent

	// [W-QUAD-CHAIN-20260914] usage 必须在「没有 choices 就返回」之前读：stream_options.include_usage 的尾帧
	// 恰恰是 {"choices":[],"usage":{...}}。此前先判 choices 再返回，尾帧整帧丢弃；而 finish_reason 帧上已经
	// 发出不带 usage 的 message_delta + message_stop —— 经本 SDK 走 OpenAI 线的流式调用 usage 恒缺。
	// 对应 TS 侧 OpenAIStreamConverter.convert 同一位置的 readStreamUsage 调用。
	frameUsage := readOpenAIStreamUsage(chunk.Usage)
	if frameUsage != nil {
		c.usage = frameUsage // 后到覆盖先到
	}

	if len(chunk.Choices) == 0 {
		// 没有 choices 的帧（usage 尾帧等）：带 usage 且有推迟中的收尾时立即补发；不带 usage 零事件。
		if frameUsage != nil && c.pendingStopReason != "" {
			events = c.emitMessageEnd(events, c.pendingStopReason)
		}
		return events, false, nil
	}

	choice := chunk.Choices[0]

	// 首个 chunk: 发送 message_start
	if !c.messageStarted {
		c.messageStarted = true
		msgJSON, _ := json.Marshal(map[string]any{
			"type": "message_start",
			"message": map[string]any{
				"id":      chunk.ID,
				"type":    "message",
				"role":    "assistant",
				"content": []any{},
				"model":   "",
			},
		})
		events = append(events, StreamEvent{Event: "message_start", Data: string(msgJSON)})
	}

	// thinking delta (reasoning_content)
	if choice.Delta.ReasoningContent != "" {
		if !c.thinkingStarted {
			c.thinkingStarted = true
			blockJSON, _ := json.Marshal(map[string]any{
				"type":          "content_block_start",
				"index":         c.blockIndex,
				"content_block": map[string]any{"type": "thinking", "thinking": ""},
			})
			events = append(events, StreamEvent{Event: "content_block_start", Data: string(blockJSON)})
		}
		deltaJSON, _ := json.Marshal(map[string]any{
			"type":  "content_block_delta",
			"index": c.blockIndex,
			"delta": map[string]any{"type": "thinking_delta", "thinking": choice.Delta.ReasoningContent},
		})
		events = append(events, StreamEvent{Event: "content_block_delta", Data: string(deltaJSON)})
	}

	// text delta (content)
	if choice.Delta.Content != "" {
		// 关闭 thinking block（如果有）
		if c.thinkingStarted && !c.thinkingStopped {
			c.thinkingStopped = true
			stopJSON, _ := json.Marshal(map[string]any{
				"type": "content_block_stop", "index": c.blockIndex,
			})
			events = append(events, StreamEvent{Event: "content_block_stop", Data: string(stopJSON)})
			c.blockIndex++
		}
		if !c.textStarted {
			c.textStarted = true
			blockJSON, _ := json.Marshal(map[string]any{
				"type":          "content_block_start",
				"index":         c.blockIndex,
				"content_block": map[string]any{"type": "text", "text": ""},
			})
			events = append(events, StreamEvent{Event: "content_block_start", Data: string(blockJSON)})
		}
		deltaJSON, _ := json.Marshal(map[string]any{
			"type":  "content_block_delta",
			"index": c.blockIndex,
			"delta": map[string]any{"type": "text_delta", "text": choice.Delta.Content},
		})
		events = append(events, StreamEvent{Event: "content_block_delta", Data: string(deltaJSON)})
	}

	// tool_calls delta
	for _, tc := range choice.Delta.ToolCalls {
		if _, exists := c.toolBlockIndex[tc.Index]; !exists {
			// 关闭 text block（如果有）
			if c.textStarted {
				stopJSON, _ := json.Marshal(map[string]any{
					"type": "content_block_stop", "index": c.blockIndex,
				})
				events = append(events, StreamEvent{Event: "content_block_stop", Data: string(stopJSON)})
				c.blockIndex++
				c.textStarted = false
			}
			c.toolBlockIndex[tc.Index] = c.blockIndex
			blockJSON, _ := json.Marshal(map[string]any{
				"type":  "content_block_start",
				"index": c.blockIndex,
				"content_block": map[string]any{
					"type":  "tool_use",
					"id":    tc.ID,
					"name":  tc.Function.Name,
					"input": map[string]any{},
				},
			})
			events = append(events, StreamEvent{Event: "content_block_start", Data: string(blockJSON)})
			c.blockIndex++ // 递增，为下一个 tool_call block 预留索引
		}
		if tc.Function.Arguments != "" {
			idx := c.toolBlockIndex[tc.Index]
			deltaJSON, _ := json.Marshal(map[string]any{
				"type":  "content_block_delta",
				"index": idx,
				"delta": map[string]any{
					"type":         "input_json_delta",
					"partial_json": tc.Function.Arguments,
				},
			})
			events = append(events, StreamEvent{Event: "content_block_delta", Data: string(deltaJSON)})
		}
	}

	// finish_reason: 关闭所有 block；message_delta + message_stop 视 usage 是否已到，立即发或推迟
	if choice.FinishReason != nil && *choice.FinishReason != "" {
		// stop_reason 映射
		stopReason := "end_turn"
		switch *choice.FinishReason {
		case "tool_calls":
			stopReason = "tool_use"
		case "length":
			stopReason = "max_tokens"
		}

		// [W-QUAD-CHAIN-20260914] 只认第一个 finish_reason：收尾已发出或已推迟时，后到的 finish_reason
		// 既不再关块，也不改写 stop_reason。
		if !c.messageClosed && c.pendingStopReason == "" {
			events = c.closeContentBlocks(events)
			if c.usage != nil {
				// usage 已在本帧或更早的帧到达：一次发出带 usage 的收尾。
				events = c.emitMessageEnd(events, stopReason)
			} else {
				// include_usage 的标准帧序里 finish_reason 帧先于 usage 尾帧。此刻收尾，message_delta 只能
				// 不带 usage，之后到的 usage 已无处安放 —— 于是推迟到 usage 帧 / [DONE] / EOF（Flush）三者
				// 先到者。块照常在这一帧关闭。
				c.pendingStopReason = stopReason
			}
		}
	}

	// [W-QUAD-CHAIN-20260914] 推迟收尾期间到达的带 choices 帧若携带 usage，同样立即补发。
	if frameUsage != nil && c.pendingStopReason != "" {
		events = c.emitMessageEnd(events, c.pendingStopReason)
	}

	return events, false, nil
}

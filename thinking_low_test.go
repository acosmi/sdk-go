package acosmi

import "testing"

func TestThinkingEffortKeepsLowAndAdvertisedMax(t *testing.T) {
	caps := ModelCapabilities{SupportsThinking: true, SupportsEffort: true, SupportsMaxEffort: true}
	for _, level := range []string{ThinkingLow, "medium", ThinkingHigh, "xhigh", ThinkingMax} {
		req := &ChatRequest{Thinking: &ThinkingConfig{Level: level}, MaxTokens: 1024}
		body, err := (&OpenAIAdapter{}).BuildRequestBody(caps, req)
		if err != nil || body["reasoning_effort"] != level {
			t.Fatalf("OpenAI %s: %v, %v", level, body, err)
		}
		body, err = (&AnthropicAdapter{}).BuildRequestBody(caps, req)
		if err != nil || body["effort"].(map[string]any)["level"] != level {
			t.Fatalf("Anthropic %s: %v, %v", level, body, err)
		}
	}
}

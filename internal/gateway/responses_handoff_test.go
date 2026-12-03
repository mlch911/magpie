package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/provider"
)

func TestDeepSeekResponsesTakesOverToolTurn(t *testing.T) {
	for _, mode := range []struct {
		name, stream, extraTools string
	}{
		{"relayed stream", "true", ""},
		{"relayed whole", "false", ""},
	} {
		t.Run(mode.name, func(t *testing.T) {
			fresh(t)
			const user = `{"type":"message","role":"user","content":[{"type":"input_text","text":"read both files"}]}`
			const foreignCall = `{"type":"function_call","id":"fc_gpt","call_id":"call_gpt","name":"read_file","arguments":"{\"path\":\"first.txt\"}"}`
			const foreignResult = `{"type":"function_call_output","call_id":"call_gpt","output":"first file contents"}`
			const ownReason = `{"type":"reasoning","id":"rs_deepseek","summary":[],"content":[{"type":"reasoning_text","text":"The first file is read. Read the second next."}]}`
			const ownCall = `{"type":"function_call","id":"fc_ds","call_id":"call_ds","name":"read_file","arguments":"{\"path\":\"second.txt\"}"}`
			const ownResult = `{"type":"function_call_output","call_id":"call_ds","output":"second file contents"}`
			const final = `{"type":"message","id":"msg_done","role":"assistant","content":[{"type":"output_text","text":"Both files read."}]}`
			const boundaryText = "Continue the pending request using the tool results above. Do not repeat completed tool calls."
			var requests []string
			var mu sync.Mutex
			up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				raw, _ := io.ReadAll(r.Body)
				items := gjson.GetBytes(raw, "input").Array()
				if gjson.GetBytes(raw, "model").String() == "gpt-6.2-sol" {
					if len(items) > 1 {
						w.WriteHeader(http.StatusTooManyRequests)
						io.WriteString(w, `{"error":{"message":"rate limited"}}`)
						return
					}
					writeHandoffTestResponse(w, raw, "resp_gpt", foreignCall)
					return
				}
				mu.Lock()
				requests = append(requests, string(raw))
				mu.Unlock()
				lastOutput, boundaryAt, ownAt, boundaryCount := -1, -1, -1, 0
				for index, item := range items {
					if item.Get("type").String() == "function_call_output" {
						lastOutput = index
						if item.Get("call_id").String() == "call_ds" && item.Get("output").String() == "second file contents" {
							ownAt = index
						}
					}
					if item.Get("role").String() == "user" && item.Get("content.0.text").String() == boundaryText {
						boundaryAt, boundaryCount = index, boundaryCount+1
					}
				}
				if lastOutput < 0 || boundaryCount != 1 || boundaryAt != lastOutput+1 {
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusBadRequest)
					io.WriteString(w, "{\"error\":{\"code\":\"invalid_request_error\",\"message\":\"The `reasoning_text` in the thinking mode must be passed back to the API.\"}}")
					return
				}
				if ownAt >= 0 && boundaryAt > ownAt {
					writeHandoffTestResponse(w, raw, "resp_done", final)
				} else {
					writeHandoffTestResponse(w, raw, "resp_ds", ownReason, ownCall)
				}
			}))
			defer up.Close()
			if err := provider.Save(provider.Provider{ID: "relay", Name: "Relay", Key: "test", Responses: up.URL + "/v1", Models: []string{"gpt-6.2-sol", "deepseek-flash"}}); err != nil {
				t.Fatal(err)
			}
			if err := provider.SaveGroup(provider.Group{ID: "handoff", Name: "Handoff", Routing: provider.Ordered, Members: []string{"relay/gpt-6.2-sol", "relay/deepseek-flash"}}); err != nil {
				t.Fatal(err)
			}
			gateway := New().Handler()
			ask := func(input string) *httptest.ResponseRecorder {
				body := `{"model":"group/handoff","stream":` + mode.stream + `,"store":false,"reasoning":{"effort":"high"},"tools":[{"type":"function","name":"read_file","parameters":{"type":"object"}}` + mode.extraTools + `],"input":[` + input + `]}`
				req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
				req.Header.Set("session-id", "tool-handoff")
				result := httptest.NewRecorder()
				gateway.ServeHTTP(result, req)
				return result
			}
			for _, turn := range []struct{ input, want string }{
				{user, "call_gpt"},
				{strings.Join([]string{user, foreignCall, foreignResult}, ","), "call_ds"},
				{strings.Join([]string{user, foreignCall, foreignResult, ownReason, ownCall, ownResult}, ","), "Both files read."},
			} {
				result := ask(turn.input)
				if result.Code != http.StatusOK || !strings.Contains(result.Body.String(), turn.want) || strings.Contains(result.Body.String(), boundaryText) {
					t.Fatalf("want %q from the serving model, got HTTP %d: %s", turn.want, result.Code, result.Body.String())
				}
			}
			mu.Lock()
			defer mu.Unlock()
			if len(requests) != 4 {
				t.Fatalf("DeepSeek asked %d times, want two refusal and retry pairs", len(requests))
			}
			for _, sent := range requests[1:] {
				calls := gjson.Get(sent, `input.#(type=="function_call")#`).Array()
				if len(calls) == 0 || calls[0].Get("call_id").String() != "call_gpt" || calls[0].Get("arguments").String() != `{"path":"first.txt"}` {
					t.Fatalf("GPT's original tool call changed: %s", sent)
				}
			}
			if !strings.Contains(requests[2], "The first file is read. Read the second next.") {
				t.Fatalf("DeepSeek did not get its own reasoning back: %s", requests[2])
			}
		})
	}
}

func writeHandoffTestResponse(w http.ResponseWriter, request []byte, id string, output ...string) {
	response := `{"id":"` + id + `","object":"response","status":"completed","output":[` + strings.Join(output, ",") + `],"usage":{"input_tokens":4,"output_tokens":2}}`
	if !gjson.GetBytes(request, "stream").Bool() {
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, response)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	io.WriteString(w, `data: {"type":"response.created","response":{"id":"`+id+`","status":"in_progress","output":[]}}`+"\n\n")
	for index, item := range output {
		frame, _ := json.Marshal(map[string]any{"type": "response.output_item.done", "output_index": index, "item": json.RawMessage(item)})
		io.WriteString(w, "data: "+string(frame)+"\n\n")
	}
	io.WriteString(w, `data: {"type":"response.completed","response":`+response+"}\n\n")
}

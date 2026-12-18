# llmcore-go

Go client for the **llmcore bridge** over gRPC, generated from the frozen
`llmcore.v1` contract. Depends only on the contract, never on Python.

## Build from a checkout

Use Go 1.26 or later and Buf v2-compatible tooling. The module pins gRPC-Go
1.86.0 and records the resolved dependency checksums in `go.sum`. A fresh
checkout needs generated stubs before the client, examples or tests can build.

```bash
go install google.golang.org/protobuf/cmd/protoc-gen-go@v1.36.11
go install google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.6.2
# Put both plugins and the buf executable on PATH.
cd bindings/go
make gen
go mod verify
make build vet
```

Buf reads the shared contract in `bindings/proto` and writes the Go sources
under `gen/llmcore/v1/`. Run `make tidy` after changing dependencies and
commit both `go.mod` and `go.sum`. The bridge tests use the Python
interpreter selected by `LLMCORE_BRIDGE_PYTHON` (see **Test** below).

## Quick start

```go
package main

import (
	"context"
	"fmt"
	"log"

	llmcore "github.com/araray/llmcore-go"
	llmcorev1 "github.com/araray/llmcore-go/gen/llmcore/v1"
)

func main() {
	c, err := llmcore.Dial("127.0.0.1:50151") // insecure (dev); see TLS below
	if err != nil { log.Fatal(err) }
	defer c.Close()

	ctx := context.Background()
	if _, err := c.EnsureCompatible(ctx, "tier0"); err != nil { log.Fatal(err) }

	res, err := c.Chat(ctx, &llmcorev1.ChatRequest{Message: "hello"})
	if err != nil { log.Fatal(err) }
	fmt.Println(res.GetText(), res.GetUsage().GetTotalTokens())

	stream, _ := c.ChatStream(ctx, &llmcorev1.ChatRequest{Message: "stream me"})
	for {
		chunk, err := stream.Recv()
		if err != nil { break } // io.EOF at clean end
		if !chunk.GetDone() { fmt.Print(chunk.GetText()) }
	}
}
```

See **USAGE.md** for the full API, TLS/mTLS, error handling, and cancellation,
and `examples/quickstart` for a runnable program.

## Surface (Tier 0)

`Chat`, `ChatStream` (cancellable), `CountTokens`, `EstimateCost`,
`ListProviders`, `ListModels`, `GetProviderDetails`, `GetInfo` /
`EnsureCompatible`, `Health`, `ReloadConfig`, `Close`. `Embed(...)` returns a
`*BridgeError` (UNSUPPORTED) — Embed is UNIMPLEMENTED in `llmcore.v1`.

## Surface (Tier 1 — sessions, vector store & presets)

Available when the bridge advertises `tier1.sessions` (sessions, context items,
presets) and/or `tier1.vector` (vector store / RAG). Negotiate with
`c.EnsureCompatible(ctx, "tier1.sessions", "tier1.vector")`.

- **Sessions:** `CreateSession`, `GetSession`, `ListSessions`, `DeleteSession`,
  `UpdateSessionName`, `ForkSession`, `CloneSession`, `DeleteMessages`,
  `GetMessagesByRange`.
- **Context items:** `AddContextItem`, `GetContextItem`, `RemoveContextItem`.
- **Vector store / RAG:** `AddDocuments`, `SearchVectorStore`,
  `ListVectorCollections`, `ListRagCollections`, `GetRagCollectionInfo`,
  `DeleteRagCollection`.
- **Context presets:** `SaveContextPreset`, `GetContextPreset`,
  `ListContextPresets`, `DeleteContextPreset`.

`examples/sessions` is a runnable end-to-end demo (create a session, add/read a
context item, index + search documents, save/read a preset, clean up). Start a
bridge with the Tier-1 fakes enabled (real backends advertise the caps without
the `*_FAKE_*` gates):

```bash
LLMCORE_BRIDGE_FAKE=1 LLMCORE_BRIDGE_FAKE_SESSIONS=1 LLMCORE_BRIDGE_FAKE_VECTOR=1 \
  python -m llmcore.bridge.cli serve --transport grpc \
  --grpc-address 127.0.0.1:50151 --insecure

# the committed minimal go.mod needs -mod=mod for `go run`:
LLMCORE_GRPC=127.0.0.1:50151 GOFLAGS=-mod=mod go run ./examples/sessions
```

See `bindings/CONTRACT.md` for the full Tier-1 contract.

## Surface (Tier 2 — audio)

Available when the bridge advertises `tier2.audio`. One-shot: `Synthesize`,
`Transcribe`, `GenerateImage`, `OCR`, `AnalyzeText`. Live duplex (each a
cancellable `Send`/`Recv`/`CloseSend` stream, `io.EOF` at the clean end):
`TranscribeStream`, `SynthesizeStream`, `VoiceAgent`.

```go
stt, _ := c.TranscribeStream(ctx)
_ = stt.Send(&llmcorev1.AudioIn{Frame: &llmcorev1.AudioIn_Audio{Audio: pcm}})
_ = stt.Send(&llmcorev1.AudioIn{Frame: &llmcorev1.AudioIn_Control{Control: llmcorev1.SttControl_STT_CONTROL_CLOSE}})
_ = stt.CloseSend()
for {
	ev, err := stt.Recv()
	if err == io.EOF { break }
	if ev.GetType() == llmcorev1.StreamEventType_STREAM_EVENT_TYPE_FINAL { fmt.Println(ev.GetText()) }
}

sp, _ := c.Synthesize(ctx, &llmcorev1.SynthesizeRequest{Text: "hello"})
_ = sp.GetAudioData() // []byte
```

## Errors

Every method returns `*BridgeError` on failure, decoded from the gRPC binary
trailing metadata `llmcore-error-bin`:

```go
var be *llmcore.BridgeError
if errors.As(err, &be) {
	// be.Category, be.Code, be.HTTPStatus, be.Retryable, be.RetryAfterMs, be.Provider, be.Model, be.GRPCCode
}
```

## Test

```bash
export LLMCORE_BRIDGE_PYTHON=/path/to/venv/bin/python   # python with namandu-llmcore[bridge]
make test
```

`harness_test.go` spawns a real `llmcore-bridge` (FakeFacade) over localhost and
the suite drives the client end to end (chat / streaming / count / cost /
catalog / control, capability negotiation, Embed UNSUPPORTED, structured error
decode incl. `RetryAfterMs`, and cancellation; plus the **Tier-2 audio** surface
— 5 unary RPCs + 3 live duplex RPCs — on a separate audio-enabled bridge via
`startBridgeAudio`). The assertions match the same fixtures proven by the
TypeScript client. *(Unix-only harness: it uses SIGTERM.)*

## Distribution

Importable Go module; tag releases (e.g. `bindings/go/v0.1.0` or a dedicated
repo) per the per-language distribution plan. Rename the module by editing
`go.mod`, `go_package_prefix` in `buf.gen.go.yaml`, and the imports, then
`make gen tidy`.

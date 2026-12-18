// NOTE: this module path is the single rename point. If you relocate the
// package, update (1) this line, (2) go_package_prefix in buf.gen.go.yaml, and
// (3) the imports in *.go. Then run `make gen && go mod tidy`.
module github.com/araray/llmcore-go

go 1.26.0

require (
	google.golang.org/grpc v1.86.0
	google.golang.org/protobuf v1.36.12
)

require (
	golang.org/x/net v0.65.0 // indirect
	golang.org/x/sys v0.51.0 // indirect
	golang.org/x/text v0.45.0 // indirect
	google.golang.org/genproto/googleapis/rpc v0.0.0-20260921155816-b14227669459 // indirect
)

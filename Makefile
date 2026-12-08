# agentkit is a pure Go library: no build targets, hosts (e.g. doge) consume
# it as a module. These targets cover the test / static-check / invariant loop.
.PHONY: test test-race vet guard tidy

test: ## run the test suite
	go test ./...

test-race: ## full regression with -race
	go test -race ./...

vet: guard ## go vet (guard first)
	go vet ./...

guard: ## 不变量：loop 依赖白名单（标准库 / loop / logging / jsonschema）
	@echo "==> guard: loop 依赖白名单（标准库 / loop / logging / jsonschema）"
	@bad=$$(go list -f '{{range .Imports}}{{println .}}{{end}}' ./loop/... | \
		grep '\.' | \
		grep -Ev '^(github\.com/Cheivin/agentkit/loop(/|$$)|github\.com/Cheivin/agentkit/logging$$|github\.com/santhosh-tekuri/jsonschema/v6$$)' || true); \
	if [ -n "$$bad" ]; then echo "loop 越界依赖:"; echo "$$bad"; exit 1; fi
	@echo "guard OK"

tidy: ## go mod tidy
	go mod tidy

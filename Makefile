# Streaming HiFT vocoder (MLX / Metal). Homebrew mlx.
CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -I/opt/homebrew/include -Isrc/vocoder
LDFLAGS  ?= -L/opt/homebrew/lib -lmlx
BIN       = build/hift_stream

$(BIN): src/vocoder/hift.cpp src/vocoder/hift_stream.cpp src/vocoder/hift.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/vocoder/hift.cpp src/vocoder/hift_stream.cpp $(LDFLAGS) -o $@

.PHONY: clean
clean:
	rm -rf build

# Streaming student_w4 decoder (MeanFlow flow + HiFT) on MLX / Metal.
CXX      ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -I/opt/homebrew/include -Isrc/vocoder
LDFLAGS  ?= -L/opt/homebrew/lib -lmlx
VOCODER   = src/vocoder/flow.cpp src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
            src/vocoder/voices.cpp src/vocoder/s3_decoder.cpp
BIN       = build/hift_stream build/s3_decode

all: $(BIN)

build/hift_stream: src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
                  src/vocoder/hift_stream.cpp src/vocoder/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
	  src/vocoder/hift_stream.cpp $(LDFLAGS) -o $@

build/s3_decode: src/vocoder/s3_decode.cpp $(VOCODER) src/vocoder/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/vocoder/s3_decode.cpp $(VOCODER) $(LDFLAGS) -o $@

.PHONY: all clean
clean:
	rm -rf build

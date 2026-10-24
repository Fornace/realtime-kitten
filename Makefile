CXX       ?= clang++
METAL     ?= xcrun -sdk macosx metal
METALLIB  ?= xcrun -sdk macosx metallib

CXXFLAGS  ?= -std=c++20 -O3 -I/opt/homebrew/include -Iinclude -Isrc/lm -Isrc/vocoder
OBJCXXFLAGS ?= $(CXXFLAGS) -fobjc-arc -ffast-math -fno-finite-math-only -Wno-unused-parameter -Wno-deprecated-declarations
LDFLAGS   ?= -L/opt/homebrew/lib -Wl,-rpath,/opt/homebrew/lib -lmlx -framework Metal -framework Foundation

VOCODER_SRC = src/vocoder/flow.cpp src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
              src/vocoder/voices.cpp src/vocoder/s3_decoder.cpp
LM_OBJ      = build/lm_ternary.o build/qwen_bpe.o
BIN         = build/kitten_lm.metallib build/hift_stream build/s3_decode \
              build/librealtime_kitten.dylib build/realtime_kitten_cli

all: $(BIN)

build/kitten_lm.metallib: src/lm/kitten_lm.metal
	@mkdir -p build
	$(METAL) -std=metal4.1 -O3 -ffast-math -fno-finite-math-only -c $< -o build/kitten_lm.air
	$(METALLIB) build/kitten_lm.air -o $@
	cp $@ src/lm/kitten_lm.metallib

build/lm_ternary.o: src/lm/lm_ternary.mm src/lm/lm_ternary.h
	@mkdir -p build
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

build/qwen_bpe.o: src/lm/qwen_bpe.cpp src/lm/qwen_bpe.h
	@mkdir -p build
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

build/realtime_kitten.o: src/realtime_kitten.mm include/realtime_kitten.h
	@mkdir -p build
	$(CXX) $(OBJCXXFLAGS) -c $< -o $@

build/librealtime_kitten.dylib: build/realtime_kitten.o $(LM_OBJ) $(VOCODER_SRC)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -dynamiclib -install_name @rpath/librealtime_kitten.dylib \
	  build/realtime_kitten.o $(LM_OBJ) $(VOCODER_SRC) $(LDFLAGS) -o $@

build/realtime_kitten_cli: src/kitten_cli.mm build/librealtime_kitten.dylib
	@mkdir -p build
	$(CXX) $(OBJCXXFLAGS) src/kitten_cli.mm -Lbuild -Wl,-rpath,@loader_path -lrealtime_kitten $(LDFLAGS) -o $@

build/hift_stream: src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
                   src/vocoder/hift_stream.cpp src/vocoder/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/vocoder/hift.cpp src/vocoder/fused_conv.cpp \
	  src/vocoder/hift_stream.cpp $(LDFLAGS) -o $@

build/s3_decode: src/vocoder/s3_decode.cpp $(VOCODER_SRC) src/vocoder/*.h
	@mkdir -p build
	$(CXX) $(CXXFLAGS) src/vocoder/s3_decode.cpp $(VOCODER_SRC) $(LDFLAGS) -o $@

.PHONY: all clean
clean:
	rm -rf build

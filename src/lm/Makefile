CXX ?= clang++
METAL ?= xcrun -sdk macosx metal
METALLIB ?= xcrun -sdk macosx metallib

CXXFLAGS ?= -std=c++20 -O3 -fobjc-arc -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter \
            -Wno-deprecated-declarations
LDFLAGS ?= -framework Metal -framework Foundation

SRC = lm_ternary.mm qwen_bpe.cpp
OBJ = $(SRC:.mm=.o)
OBJ := $(OBJ:.cpp=.o)

all: kitten_lm.metallib test_lm tok_check

kitten_lm.metallib: kitten_lm.metal
	$(METAL) -std=metal4.1 -O3 -ffast-math -fno-finite-math-only -c $< -o kitten_lm.air
	$(METALLIB) kitten_lm.air -o $@

%.o: %.mm lm_ternary.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

test_lm: test_lm.o $(OBJ)
	$(CXX) -o $@ $^ $(LDFLAGS)

tok_check: tok_check.o qwen_bpe.o
	$(CXX) -o $@ $^ $(LDFLAGS)

clean:
	rm -f *.o kitten_lm.air kitten_lm.metallib test_lm tok_check

.PHONY: all clean

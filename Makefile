# Komi Makefile (Linux / MinGW). For MSVC use CMakeLists.txt.
CXX ?= g++
EXE ?= komi
ARCH ?= native
SRCS = $(wildcard src/*.cpp)
CXXFLAGS = -std=c++17 -O3 -DNDEBUG -flto -march=$(ARCH) -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS = -flto -pthread

ifeq ($(OS),Windows_NT)
  LDFLAGS += -static
  EXE := $(EXE).exe
endif

all: $(EXE)

$(EXE): $(SRCS) src/*.h
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(EXE) $(LDFLAGS)

debug:
	$(CXX) -std=c++17 -O1 -g -fsanitize=address,undefined -pthread $(SRCS) -o $(EXE)-debug

clean:
	rm -f $(EXE) $(EXE).exe $(EXE)-debug

.PHONY: all debug clean

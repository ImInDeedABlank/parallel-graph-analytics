UNAME_S := $(shell uname -s 2>/dev/null || echo Windows)

ifeq ($(UNAME_S),Darwin)
    LIBOMP_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
    ifneq ($(LIBOMP_PREFIX),)
        CXX := clang++
        CXXFLAGS := -O3 -std=c++17 -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
        LDFLAGS := -L$(LIBOMP_PREFIX)/lib -Wl,-rpath,$(LIBOMP_PREFIX)/lib -lomp
    else
        CXX := $(shell for c in g++-16 g++-15 g++-14 g++-13 g++-12; do command -v $$c 2>/dev/null && break; done)
        CXXFLAGS := -O3 -std=c++17 -fopenmp
        LDFLAGS :=
    endif
    EXT :=
else ifeq ($(UNAME_S),Linux)
    CXX := g++
    CXXFLAGS := -O3 -std=c++17 -fopenmp
    LDFLAGS :=
    EXT :=
else
    CXX := g++
    CXXFLAGS := -O3 -std=c++17 -fopenmp -static
    LDFLAGS :=
    EXT := .exe
endif

all: graph_bench$(EXT) sssp_bench$(EXT)

graph_bench$(EXT): src/graph_bench.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

sssp_bench$(EXT): src/sssp_bench.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

run: graph_bench$(EXT)
	./graph_bench$(EXT) --suite stage3 --outdir results/run_output --runs 5

clean:
	rm -f graph_bench graph_bench.exe sssp_bench sssp_bench.exe

.PHONY: all run clean

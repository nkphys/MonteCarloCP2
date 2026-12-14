CXX = g++
EXENAME ?= MC_CP2
CXXFLAGS ?= -O3 -std=c++11
CPPFLAGS += -Isrc
OPENMP ?= 1
ifeq ($(OPENMP),1)
CXXFLAGS += -fopenmp
endif

.PHONY: all clean test
all: $(EXENAME)

$(EXENAME): main.cpp $(wildcard src/*.h)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) main.cpp -o $@ $(LDFLAGS) $(LDLIBS)

EnergyAnsatz: $(EXENAME)
	cp $(EXENAME) EnergyAnsatz

test:
	python3 tests/test_mc.py

clean:
	rm -f $(EXENAME) EnergyAnsatz main.o

#!/bin/bash
ABI3_TAG="${3:-0x030A0000}"
swig -c++ -python cbinder/CTree.i
#g++ -fPIC -fopenmp -c cbinder/CTree_utils.cpp cbinder/CTree.cpp cbinder/CTree_wrap.cxx -I $1
g++ -O2 -fPIC -fopenmp -DPY_SSIZE_T_CLEAN -DPy_LIMITED_API=${ABI3_TAG} -c cbinder/CTree_utils.cpp cbinder/CTree.cpp cbinder/CTree_wrap.cxx -I $(python3-config --includes)
g++ -O2 -fPIC -fopenmp -DPY_SSIZE_T_CLEAN -DPy_LIMITED_API=${ABI3_TAG} -shared CTree_utils.o CTree.o CTree_wrap.o -o _CTree.so
rm CTree_utils.o CTree.o CTree_wrap.o

#pragma once

#include "src/misc/string.h"



class Args {
public:
    TString fullCmd;

    TString inpPath; //model definition
    TString outPath; //path to saving model

    TString dataPath;
    TString validPath;
    TString testPath;
    int dataRndSeed = 0;
    double learnSize = 0.80; //Split data on the learn, valid, test
    double validSize = 0.05; //Split data on the learn, valid, test
    double testSize  = 0.05; //Split data on the learn, valid, test

    double tesint  = 0.10; //Split data on the learn and test
    double pSkip = 0.0f;
    int lastDup = 1;   //use only last duplication of input.

    int rndSeed     = 0;

    int maxTime   = 9999;
    int maxEpochs = 9999;
    double pBack   = 0.4;

    double lossFunc = 2.0f;
    std::size_t skipHeader = 0;

    char csvSep = ',';

    bool force = false;



    static Args parse(const int argc, const char* argv[] );
#undef GET_ARG


};

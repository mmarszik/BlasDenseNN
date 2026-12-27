#pragma once

#include "src/misc/string.h"



class Args {
public:
    TString fullCmd;

    TString inpPath; //model definition
    TString outPath; //path to saving model

    double pTrain  = 1.00;
    double pValid  = 0.00;
    double pTest   = 0.00;

    TString dataPath = "/home/m/Pobrane/input_enn_22A_5x5.tail2m";
    TString validPath;
    TString testPath;
    std::size_t dataRndSeed = 1;

    double pSkip = 0.0f;
    int lastDup = 1;   //use only last duplication of input.

    std::size_t rndSeed     = 1;

    int maxTime   = 9999;
    int maxEpochs = 9999;
    int batchSize = 4096;

    double lossFunc = 2.0f;
    std::size_t skipHeader = 0;

    char csvSep = ',';

    bool force = false;

    double lrnRate = 0.001;
    double beta1   = 0.9;
    double beta2   = 0.999;



    static Args parse(const int argc, const char* argv[] );
#undef GET_ARG


};

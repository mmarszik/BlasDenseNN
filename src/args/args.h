#pragma once

#include "src/misc/string.h"



class Args {
public:
    TString fullCmd;

    TString inpPath; //model definition
    TString outPath; //path to saving model

    double pTrain  = 0.90;
    double pValid  = 0.05;
    double pTest   = 0.05;

    TString dataPath = "/home/m/.local/share/SoftwareMariuszMarszalkowski/MxDotsAndBoxes/input_enn_32A_5x5";
    TString validPath;
    TString testPath;
    std::size_t dataRndSeed = 0;

    double pSkip = 0.0f;
    int lastDup = 1;   //use only last duplication of input.

    std::size_t rndSeed     = 0;

    int maxTime   = 9999;
    int maxEpochs = 9999;
    int batchSize = 2;

    double lossFunc = 2.0f;
    std::size_t skipHeader = 0;

    char csvSep = ',';

    bool force = false;



    static Args parse(const int argc, const char* argv[] );
#undef GET_ARG


};

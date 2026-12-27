#include <omp.h>
#include <cblas.h>

#include <ctime>
#include <iostream>
#include <vector>

#include "core/aalloc.h"
#include "core/network.h"
#include "args/args.h"

#include "data/data.h"

//#include "sand_box.h"

using namespace BDNN;

/*
int main(const int argc, const char *argv[]) {

    Network net( {3,1} , 128 , 64 , ACT_F::LRELU  );
    net.uniformRnd( 2 , -0.1 , +0.1 , -0.1 , +0.1 );
    net.print();

    std::vector<TFloat> inp = {
        1, 1, 1,
        2, 2, 2,
        3, 3, 3,
    };
    std::vector<TFloat> target = {
        1,
        2,
        3,
    };
    std::vector<TFloat> dY = {
        0,
        0,
        0,
    };


    CFloat mse = net.forwardBatch( &inp[0], 3, &target[0], &dY[0] );

    for( std::size_t i=0 ; i<3 ; i++ ) {
        std::cerr << dY[i] << ",";
    }
    std::cerr << std::endl;

    std::cerr << mse << std::endl;

    // net.gradientOne( &inpOut[0] );
    // net.printGradient();

    return 0;
}
*/


int main(const int argc, const char *argv[]) {
    openblas_set_num_threads(1);

    const Args args = Args::parse(argc,argv);

    //BDNN::DenseLayer::runGradientCheck();

    Data::Data trainData,validData,testData;
    Data::loadFromCsv( trainData, validData, testData,
        args.pTrain,
        args.pValid,
        args.pTest,
        args.dataPath,
        args.dataRndSeed,
        args.lastDup,           //max duplicates
        args.skipHeader,
        args.pSkip,
        args.csvSep
    );

    Network net( {trainData.getInpSize(),72,64,56,48,40,40,1} , 4096 , 8 , ACT_F::LRELU  );
    net.uniformRnd( 2 , -0.5 , +0.5 , -0.5 , 0.5 );

    TVec<TFloat> input,target;

    TRnd rnd( args.dataRndSeed+1 );

    net.resetAdam();

    const std::time_t start = std::time(nullptr);
    const std::size_t batchesNumber = trainData.getBatchesNumber( args.batchSize );
    std::cerr << "batchesNumber:" << batchesNumber << std::endl;
    std::size_t adamStep = 0;
    for( std::size_t epoch=0 ; epoch<10 ; epoch++ ) {
        trainData.shuffleIdx(rnd);
        TFloat mse = 0;
        for( std::size_t batchNo=0 ; batchNo<batchesNumber ; batchNo++ ) {
            const std::size_t batchSize = trainData.getBatch( batchNo , args.batchSize, input, target );
            mse += net.adamStep( input.data(), target.data(),batchSize,++adamStep,batchesNumber,args.lrnRate,args.beta1,args.beta2);
        }
        mse /= trainData.size();
        std::cerr << epoch << "] MSE:" << mse << "; time:" << (std::time(nullptr) - start) << "s" << std::endl;
    }






    return 0;
}



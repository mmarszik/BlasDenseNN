#include <iostream>
#include <vector>

#include "core/aalloc.h"
#include "core/network.h"
#include "args/args.h"

#include "data/data.h"

//#include "sand_box.h"

using namespace BDNN;

int main(const int argc, const char *argv[]) {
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

    Network net( {trainData.getInpSize(),2,1} , 128 , 64 , ACT_F::LRELU  );
    net.uniformRnd( 2 , -0.1 , +0.1 , -0.1 , 0.1 );

    TVec<TFloat> input,target;

    TRnd rnd( args.dataRndSeed+1 );

    const std::size_t batchesNumber = trainData.getBatchesNumber( args.batchSize );
    std::size_t adamStep = 0;
    for( std::size_t epoch=0 ; epoch<10 ; epoch++ ) {
        trainData.shuffleIdx(rnd);
        TFloat mse = 0;
        for( std::size_t batchNo=0 ; batchNo<batchesNumber ; batchNo++ ) {
            const std::size_t batchSize = trainData.getBatch( batchNo , args.batchSize, input, target );
            mse += net.adamStep( input.data(), target.data(),batchSize,++adamStep,batchesNumber);
        }
        mse /= trainData.size();
        std::cerr << "MSE:" << mse << std::endl;
    }




    // net.uniformRnd( 2 , -0.1 , +0.1 , 0.0 , 0.0 );
    // net.print();
    // std::vector<TFloat> inpOut = {4, 2, 5};
    // CFloat out = net.forwardOne( &inpOut[0] );
    // std::cerr << out << std::endl;
    // net.gradientOne( &inpOut[0] );
    // net.printGradient();


    return 0;
}


#include <random>
#include <filesystem>
#include <unordered_set>

#include "args.h"
#include "get_arg.h"



Args Args::parse(const int argc, const char *argv[]) {
    Args args;
    std::unordered_set<TString> repeat;
    args.fullCmd = argv[0];
    for( int i=1 ; i<argc ; i++ ) {
        args.fullCmd += TString(" ") + argv[i];

        GET_CMDLINE_ARG( inpPath );
        GET_CMDLINE_ARG( outPath );

        GET_CMDLINE_ARG( dataPath );
        GET_CMDLINE_ARG( validPath );
        GET_CMDLINE_ARG( testPath );

        GET_CMDLINE_ARG( pTrain );
        GET_CMDLINE_ARG( pValid );
        GET_CMDLINE_ARG( pTest );

        GET_CMDLINE_ARG( dataRndSeed );

        GET_CMDLINE_ARG( pSkip );
        GET_CMDLINE_ARG( lastDup );

        GET_CMDLINE_ARG( rndSeed );

        GET_CMDLINE_ARG( maxTime );
        GET_CMDLINE_ARG( maxEpochs );

        GET_CMDLINE_ARG( lossFunc );
        GET_CMDLINE_ARG( skipHeader );

        GET_CMDLINE_ARG( csvSep );
        GET_CMDLINE_ARG( force );

        throw std::runtime_error(TString("unknow command line arg: ") + argv[i] );
    }
    //TODO:
    return args;

    EXISTS_ARG( inpPath  );
    EXISTS_ARG( outPath  );
    EXISTS_ARG( dataPath );

    if( ! std::filesystem::exists( args.inpPath ) ) {
        throw std::runtime_error(TString("not exists input path:") + args.inpPath );
    }
    if( args.force || ! std::filesystem::exists( args.outPath ) ) {
        throw std::runtime_error(TString("outPath exists (use force):") + args.outPath );
    }
    if( ! std::filesystem::exists( args.dataPath ) ) {
        throw std::runtime_error(TString("dataPath not exists:") + args.dataPath );
    }

    if( args.pSkip >= 1.0f ) {
        throw std::runtime_error( TString("do you want skip whole data set? args.pSkip == " ) + std::to_string( args.pSkip)  );
    }
    if( args.lastDup < 1 ) {
        throw std::runtime_error( "Invalid lastDup" );
    }
    if( args.rndSeed == 0 ) {
        args.rndSeed = std::random_device()();
    }
    if( args.dataRndSeed == 0 ) {
        args.dataRndSeed = std::random_device()();
    }

    if( args.pTrain < 0 ) { throw std::runtime_error( "Invalid train size" ); }
    if( args.pValid < 0 ) { throw std::runtime_error( "Invalid valid size" ); }
    if( args.pTest  < 0 ) { throw std::runtime_error( "Invalid test size" ); }

    {
        const double sum = args.pTrain + args.pValid + args.pTest;
        if( sum <= 0 ) { throw std::runtime_error( "pTrain + pValid + pTest <= 0" ); }
        args.pTrain /= sum;
        args.pValid /= sum;
        args.pTest /= sum;
    }

    return args;
}

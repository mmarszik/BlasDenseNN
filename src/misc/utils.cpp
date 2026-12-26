#include "utils.h"


TString trim(TString s) {
    while(s.size()>0 && std::isspace(s.front()) ) { s.erase(0,1); }
    while(s.size()>0 && std::isspace(s.back())  ) { s.pop_back(); }
    return s;
}

TString lower(TString s) {
    for( char &c : s ) {
        c = std::tolower(c);
    }
    return s;
}

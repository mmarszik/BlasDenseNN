TEMPLATE = app
CONFIG += console c++17
CONFIG -= app_bundle
CONFIG -= qt

SOURCES += \
        aalloc.cpp \
        dense_layer.cpp \
        main.cpp \
        network.cpp \
        rnd.cpp \
        sand_box.cpp

unix:!macx: LIBS += -L/usr/lib/x86_64-linux-gnu/openblas-pthread/  -lopenblas

INCLUDEPATH += /usr/include/x86_64-linux-gnu/openblas-pthread/

#unix:!macx: PRE_TARGETDEPS += /usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.a

HEADERS += \
    aalloc.h \
    defs.h \
    dense_layer.h \
    network.h \
    rnd.h \
    sand_box.h

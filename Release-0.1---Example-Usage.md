## Overview
This page demonstrates how MIGraphX version 0.1 can be used to speed up deep learning inference.  It walks through steps of importing an ONNX model, compiling that model and then executing the model with input data.  The particular application uses Resnet50 to classify images.

## Limitations
Release 0.1, the first release of MIGraphX is a technology demonstration that has sufficient functionality to do end-to-end steps for speeding machine learning inference. However, it also still has a number of limitations that we expect to remove as functionality is added in future releases.  Some of these limitations include:
* A formal API has not yet been defined.  This example makes calls directly to MIGraphX routines that will likely be replaced with a more formal interface definition.  Hence, header files, routines, arguments may all change. These instructions are not expected to work for future versions of MIGraphX.
* No support for multiple GPUs.
* No support for machine learning training.

## Prerequisites and preparation
First, install the AMD ROCm platform. Details are [here](https://rocm.github.io/ROCmInstall.html).

Next, install other ROCm related libraries including MIOpen version 1.6 or greater:
> sudo apt install rocm-libs miopen-hip

Either install a pre-built version 0.1 of MIGraph (where?) or follow instructions to build MIGraph 0.1 (where?).  As part of this installation/build several dependencies will need to satisfied:
* MIGraph uses the Google Protobuf library.  The default version of this library provided with distributions such as Ubuntu (libprotobuf-dev) is not configured with large enough buffers for MIGraph.  One way around this is to build libprotobuf from source:

## Importing ONNX into MIGraph

## Compiling the model

## Inference

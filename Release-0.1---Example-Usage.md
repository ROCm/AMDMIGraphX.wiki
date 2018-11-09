## Overview
This page demonstrates how MIGraphX version 0.1 can be used to speed up deep learning inference.  It walks through steps of importing an ONNX model, compiling that model and then executing the model with input data.  The particular application uses Resnet50 to classify images.

## Limitations
Release 0.1, the first release of MIGraphX is a technology demonstration that has sufficient functionality to do end-to-end steps for speeding machine learning inference. However, it also still has a number of limitations that we expect to remove as functionality is added in future releases.  Some of these limitations include:
* A formal API has not yet been defined.  This example makes calls directly to MIGraphX routines that will likely be replaced with a more formal interface definition.  Hence, header files, routines, arguments may all change. These instructions are not expected to work for future versions of MIGraphX.
* Partial support for ONNX layers and operators. Examples used for this demo and some others should work. However, trying other ONNX models one may encounter functionality not yet implemented.
* No support for multiple GPUs.
* No support for machine learning training.

## Prerequisites and preparation
First, install the AMD ROCm platform. Details are [here](https://rocm.github.io/ROCmInstall.html).

Next, install other ROCm related libraries including MIOpenX version 1.6 or greater:
> sudo apt install rocm-libs miopen-hip

Either install a pre-built version 0.1 of MIGraphX (where?) or follow instructions to build MIGraph 0.1 (where?).  As part of this installation/build several dependencies will need to satisfied:
* MIGraphX uses the Google Protobuf library.  The default version of this library provided with distributions such as Ubuntu (libprotobuf-dev) is not configured with large enough buffers for MIGraphX.  One way around this is to build libprotobuf from source.  Version v3.2.1 built from [https://github.com/protocolbuffers/protobuf](github) worked for this example.

Set up your compiler and linker environment to use MIGraphX headers at compilation and to link against MIGraphX libraries. If MIGraphX is installed at $(MIGRAPHX), the following Makefile definitions can be used with g++:

> CXXFLAGS=-std=c++14

> MIGRAPHX_INCLUDES= -I $(MIGRAPHX)/src/include -I $(MIGRAPHX)/src/targets/gpu/include

> MIGRAPHX_LIBS = -L $(MIGRAPH)/build/src -lmigraph -L $(MIGRAPHX)/build/src/onnx -lmigraph_onnx -L $(MIGRAPHX)/build/src/targets/gpu -lmigraph_gpu

Add MIGraphX header definitions to the program source. For this example, the following are used:

> #include <migraph/onnx.hpp>

> #include <migraph/gpu/hip.hpp>

> #include <migraph/gpu/target.hpp>

## Importing ONNX into MIGraph

MIGraphX works with a variety of ONNX files. For this example, we will use a [trained model as generated from pytorch 0.4.0](https://pytorch.org/docs/stable/torchvision/models.html).  As described on [this page](https://pytorch.org/get-started/previous-versions/), pytorch can be installed with

> conda install pytorch=0.4.0 -c pytorch

Once we have pytorch installed, the following python code creates our ONNX file:

> import torch

> import torchvision.models as models

> batch_size = 1

> resnet50 = models.resnet50(pretrained=True)

> resnet50.eval()

> torch.onnx.export(resnet50, torch.randn(batch_size,3,224,224), "resnet50.onnx")

The result of the preceding steps is an ONNX file, resnet50.onnx that can be loaded into our C++ application.  The code to do this is simply a call to the migraphx::parse_onnx routine.  This returns a migraphx::program object (reminder, these calls may change once a more formal API is defined):

> using migraphx;

> program prog = parse_onnx("resnet50.onnx");

## Compiling the model
Once our application has parsed the ONNX file, the next step is to optimize the graph. Release 0.1 includes basic optimizations including fusing adjacent operators, graph transformations and optimizing memory usage.  The compilation step also "lowers" the graph to a GPU target representation. The lowering includes allocating space and copying literal weights on the GPU.  All these steps happen with a single call.

> prog.compile(migraph::gpu::target{});

## Inference

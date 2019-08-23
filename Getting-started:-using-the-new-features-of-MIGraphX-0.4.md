## New Features in MIGraphX 0.4
MIGraphX 0.4 supports the following new features:
* Quantization support for fp16 and int8
* Support for NLP models, particularly BERT with both Tensorflow and ONNX examples

This page provides examples and pointers of how to use these new features.

## Quantization
Release 0.4 adds support for INT8 quantization as well as FP16 previously introduced in release 0.3.  One aspect that int8 quantization differs from fp16 is that MIGraphX needs to determine "scale factors" to convert between fp32 and int8 values.  There are two methods of determining such scale factors:
* MIGraphX has built-in heuristics to pick factors or
* MIGraphX quantization int8 quantization functions can accept as input a set of "calibration data". The model is run with this calibration data and scale factors are determined by measuring intermediate inputs.  The format of the quantization data is the same as data later used for evaluation

The APIs MIGraphX provides for quantization have been updated to the following:
```
...to be added...
```

## BERT, natural language processing (NLP) model
Release 0.4 includes improvements so that MIGraphX can optimize the BERT NLP model.  Cookbook examples are included for both ONNX and Tensorflow frozen graphs.  These examples are based on the following repositories:
* [Tensorflow: Google Research BERT](https://github.com/google-research/bert)
* [Pytorch: huggingface, Pytorch-transformers, BERT](https://github.com/huggingface/pytorch-transformers)

### Cookbook: ONNX BERT model based on pytorch-transformers repository

1. Create an ONNX file saved from pytorch-pretrained-transformers repository
The first part here is to get sources of the pytorch repository
```
prompt% git clone https://github.com/huggingface/pytorch-transformers
```
The next step is to modify the pytorch/transformers/examples/run_glue.py script to dump an ONNX file after the training step completes.  We do this by adding the following code
```
with torch.no_grad():
   model.eval()
   torch.onnx.export(model(batch[0],batch[1],batch[2]),
                     'bert_'+args.task_name.lower()+str(args.eval_batch_size)+'.onnx',verbose=True)
```
immediately following the code that says
```
if args.output_mode == "classification":
   preds = np.argmax(preds, axis=1)
elif args.output_mode == "regression":
   preds = np.squeeze(preds)
```
The torch.onnx.export call saves an ONNX file for the model, assuming three inputs.
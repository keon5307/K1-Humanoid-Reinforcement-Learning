#!/usr/bin/env python3
"""Read-only ONNX -> differentiable Torch actor preflight; not a PPO checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Actor(nn.Module):
    """Execute the supported ONNX inference graph, with Gemm weights trainable."""
    SUPPORTED = {'Constant','Identity','Gemm','MatMul','Add','Sub','Mul','Div','Sqrt','Elu','Relu','Tanh','Sigmoid','Clip','Neg'}
    def __init__(self, model):
        super().__init__()
        from onnx import numpy_helper, helper
        g = model.graph
        constants = {t.name: numpy_helper.to_array(t).copy() for t in g.initializer}
        inputs = [v.name for v in g.input if v.name not in constants]
        if len(inputs) != 1 or len(g.output) != 1:
            raise ValueError('Expected single-input, single-output actor')
        self.input_name, self.output_name = inputs[0], g.output[0].name
        self.nodes, self.lookup = [], {}
        trainable = set()
        for node in g.node:
            if node.domain not in ('','ai.onnx') or node.op_type not in self.SUPPORTED or len(node.output) != 1:
                raise ValueError(f'Unsupported node: {node.domain}:{node.op_type}')
            attr = {a.name:helper.get_attribute_value(a) for a in node.attribute}
            if node.op_type == 'Constant':
                if 'value' not in attr:
                    raise ValueError('Unsupported Constant encoding')
                constants[node.output[0]] = numpy_helper.to_array(attr['value']).copy()
                continue
            if node.op_type == 'Gemm':
                trainable.update(x for x in node.input[1:] if x)
            if node.op_type == 'MatMul' and len(node.input) == 2:
                trainable.add(node.input[1])
            self.nodes.append((node.op_type, tuple(node.input), node.output[0], attr))
        for i,(name,array) in enumerate(constants.items()):
            key = f'c{i}'
            tensor = torch.from_numpy(np.asarray(array).copy())
            if name in trainable and tensor.is_floating_point():
                self.register_parameter(key, nn.Parameter(tensor))
            else:
                self.register_buffer(key,tensor)
            self.lookup[name] = key
        if not list(self.parameters()):
            raise ValueError('No trainable matrix parameters found')
    def forward(self, x, extra=None):
        v = {name:getattr(self,key) for name,key in self.lookup.items()}
        v[self.input_name] = x
        for op,ins,out,a in self.nodes:
            t = [v[n] if n else None for n in ins]
            z = t[0]
            if op == 'Gemm':
                A = z.transpose(-1,-2) if a.get('transA',0) else z
                B = t[1].transpose(-1,-2) if a.get('transB',0) else t[1]
                r = a.get('alpha',1.) * (A @ B)
                if len(t)>2 and t[2] is not None: r = r + a.get('beta',1.) * t[2]
            elif op == 'MatMul': r = z @ t[1]
            elif op == 'Identity': r = z
            elif op == 'Add': r = z + t[1]
            elif op == 'Sub': r = z - t[1]
            elif op == 'Mul': r = z * t[1]
            elif op == 'Div': r = z / t[1]
            elif op == 'Sqrt': r = z.sqrt()
            elif op == 'Elu': r = torch.nn.functional.elu(z, alpha=a.get('alpha',1.))
            elif op == 'Relu': r = z.relu()
            elif op == 'Tanh': r = z.tanh()
            elif op == 'Sigmoid': r = z.sigmoid()
            elif op == 'Neg': r = -z
            elif op == 'Clip':
                lo=t[1] if len(t)>1 and t[1] is not None else a.get('min',None)
                hi=t[2] if len(t)>2 and t[2] is not None else a.get('max',None)
                r=z
                if lo is not None: r=torch.maximum(r,torch.as_tensor(lo,device=z.device,dtype=z.dtype))
                if hi is not None: r=torch.minimum(r,torch.as_tensor(hi,device=z.device,dtype=z.dtype))
            else: raise AssertionError(op)
            if extra is not None and out == self.first_affine_out:
                r = r + extra
            v[out] = r
        return v[self.output_name]


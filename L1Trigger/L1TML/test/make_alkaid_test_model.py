"""Makes test/data/alkaid_test_model.json, the dummy model used by testAlkaidModel.cppunit.cc.
   Needs Python >= 3.10 with alkaid 0.8.2
   Model: 2 inputs, truncated to ap_fixed<6,4> (steps of 0.25, range [-8, 8)), then
    y0 = relu(x0 + 2*x1 + 0.5)
    y1 = relu(x0 - x1)
"""

from pathlib import Path

import numpy as np
from alkaid.trace import FVArrayInput, trace
from alkaid.trace.ops import quantize, relu

W = np.array([[1.0, 1.0], [2.0, -1.0]])
b = np.array([0.5, 0.0])

inp = FVArrayInput((2,))
x = quantize(inp, 1, 3, 2)  # signed, 3 integer bits (excluding sign), 2 fractional bits
y = relu(x @ W + b)
model = trace(inp, y)
model.save(Path(__file__).parent / "data" / "alkaid_test_model.json")

# the values hard-coded in testAlkaidModel.cppunit.cc
inputs = np.array([[1, 2], [3, -1], [0.3, 0.6], [-2, 1], [7.75, 7.75]])
print(model.predict(inputs))

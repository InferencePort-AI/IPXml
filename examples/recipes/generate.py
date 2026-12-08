"""Generate tiny ONNX graphs exercising native int64 and recurrent graph execution."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workload"))
from generate_model import integer, message, node

def info(name, dims, dtype):
    shape = b"".join(message(1, integer(1, d)) for d in dims)
    return message(1, name) + message(2, message(1, integer(1, dtype) + message(2, shape)))

def graph(path, op, inputs, output, dtype):
    g = (message(1, node([i[0] for i in inputs], output[0], op)) + message(2, path.stem)
         + b"".join(message(11, info(name, shape, dtype)) for name, shape in inputs)
         + message(12, info(output[0], output[1], dtype)))
    path.write_bytes(integer(1,8) + message(7,g) + message(8,integer(2,13)))

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
graph(root/"increment.onnx", "Add", [("x",[1,1]),("step",[1,1])], ("next",[1,1]), 7)
graph(root/"tokens.onnx", "Identity", [("tokens",[1,6])], ("ids",[1,6]), 7)
graph(root/"half.onnx", "Identity", [("x",[1,2])], ("y",[1,2]), 10)

# Dynamic batch identity graph with symbolic first dimension.
def dynamic_info(name, dtype):
    shape=message(1,message(2,"batch"))+message(1,integer(1,2))
    return message(1,name)+message(2,message(1,integer(1,dtype)+message(2,shape)))
g=message(1,node(["x"],"y","Identity"))+message(2,"dynamic_identity")+message(11,dynamic_info("x",1))+message(12,dynamic_info("y",1))
(root/"batch.onnx").write_bytes(integer(1,8)+message(7,g)+message(8,integer(2,13)))

# Recurrent decoder: cache accumulates tokens. Logit 2 overtakes logit 1
# after the fourth invocation, so the test verifies cache handoff and EOS.
from generate_model import tensor
def attr_node(inputs,output,op,name,value):
    return node(inputs,output,op)+message(5,message(1,name)+integer(3,value)+integer(20,2))
g=(message(1,node(["token","past"],"present","Add"))
   +message(1,attr_node(["present"],"present_f","Cast","to",1))
   +message(1,attr_node(["prefix","present_f"],"logits","Concat","axis",1))
   +message(2,"cached_decoder")+message(5,tensor("prefix",[1,2],[0.,3.]))
   +message(11,info("token",[1,1],7))+message(11,info("past",[1,1],7))
   +message(12,info("present",[1,1],7))+message(12,info("logits",[1,3],1)))
(root/"decoder.onnx").write_bytes(integer(1,8)+message(7,g)+message(8,integer(2,13)))

# Dynamic-batch recurrent decoder: independent cache rows, constant logit 3
# built by broadcast so any batch size works.
def dinfo(name,dims,dtype):
    shape=message(1,message(2,"batch"))+b"".join(message(1,integer(1,d)) for d in dims)
    return message(1,name)+message(2,message(1,integer(1,dtype)+message(2,shape)))
g=(message(1,node(["token","past"],"present","Add"))
   +message(1,attr_node(["present"],"present_f","Cast","to",1))
   +message(1,node(["present_f","zero"],"zero_col","Mul"))
   +message(1,node(["zero_col","three"],"three_col","Add"))
   +message(1,attr_node(["zero_col","three_col","present_f"],"logits","Concat","axis",1))
   +message(2,"continuous_decoder")+message(5,tensor("zero",[1],[0.]))+message(5,tensor("three",[1],[3.]))
   +message(11,dinfo("token",[1],7))+message(11,dinfo("past",[1],7))
   +message(12,dinfo("present",[1],7))+message(12,dinfo("logits",[3],1)))
(root/"continuous.onnx").write_bytes(integer(1,8)+message(7,g)+message(8,integer(2,13)))

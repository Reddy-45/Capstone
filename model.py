import torch
import torch.nn as nn
import torch.nn.functional as F
import inspect
import operator
import typing

from pathlib import Path
from google.colab import drive, files
from torch_geometric.nn import GATConv
from torch_geometric.inspector import Inspector, Parameter, Signature
from torch_geometric.nn.aggr.basic import SumAggregation
from torch_geometric.nn.dense.linear import Linear as PyGLinear

drive.mount("/content/drive")

MODEL_DIR = Path("/content/drive/MyDrive/GAT_Project_Models")

# Exact architecture used by AEGIS
class GATDQN(nn.Module):
    def __init__(self, n_employees=60):
        super().__init__()
        self.gat1 = GATConv(7, 32, heads=4, concat=True)
        self.gat2 = GATConv(128, 4, heads=4, concat=True)
        self.q_head = nn.Sequential(
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, edge_index):
        h = F.elu(self.gat1(x, edge_index))
        h = F.elu(self.gat2(h, edge_index))
        ge = h.mean(dim=0, keepdim=True).expand(h.size(0), -1)
        return self.q_head(
            torch.cat([h, ge], dim=-1)
        ).squeeze(-1)


confirmation = input(
    "If these are your original unmodified models, "
    "type OWN VERIFIED: "
).strip()

if confirmation != "OWN VERIFIED":
    raise RuntimeError("Model export cancelled.")

# Reuse previously converted weights, if available.
candidates = [
    MODEL_DIR / "pomdp_seed_1_state_dict.pth",
    *Path("/content").glob("CP4_*/pomdp_seed_1_state_dict.pth")
]

existing = next((p for p in candidates if p.is_file()), None)

if existing:
    weights = torch.load(
        existing, map_location="cpu", weights_only=True
    )
    print("Using existing tensor-only checkpoint:", existing)

else:
    source = MODEL_DIR / "pomdp_seed_1.pth"

    allowed = {
        "__main__.GATDQN": GATDQN,
        "_operator.getitem": operator.getitem,
        "builtins.int": int,
        "builtins.type": type,
        "inspect._empty": inspect._empty,
        "torch.nn.modules.activation.ReLU": nn.ReLU,
        "torch.nn.modules.container.Sequential": nn.Sequential,
        "torch.nn.modules.linear.Linear": nn.Linear,
        "torch_geometric.inspector.Inspector": Inspector,
        "torch_geometric.inspector.Parameter": Parameter,
        "torch_geometric.inspector.Signature": Signature,
        "torch_geometric.nn.aggr.basic.SumAggregation": SumAggregation,
        "torch_geometric.nn.conv.gat_conv.GATConv": GATConv,
        "torch_geometric.nn.dense.linear.Linear": PyGLinear,
        "typing.OrderedDict": typing.OrderedDict,
        "typing.Union": typing.Union
    }

    required = set(
        torch.serialization.get_unsafe_globals_in_checkpoint(source)
    )

    if required - set(allowed):
        raise RuntimeError(
            f"Unexpected checkpoint classes: {required-set(allowed)}"
        )

    with torch.serialization.safe_globals(
        [(allowed[name], name) for name in required]
    ):
        original = torch.load(
            source, map_location="cpu", weights_only=True
        )

    weights = {
        k: v.detach().cpu().clone()
        for k, v in original.state_dict().items()
    }

# Validate compatibility and numerical integrity.
if not isinstance(weights, dict) or not weights:
    raise ValueError("Invalid state dictionary.")

for k, v in weights.items():
    if not isinstance(v, torch.Tensor):
        raise ValueError(f"Invalid tensor: {k}")
    if not torch.isfinite(v).all().item():
        raise ValueError(f"Non-finite weights: {k}")

model = GATDQN()
model.load_state_dict(weights, strict=True)
model.eval()

with torch.inference_mode():
    q = model(
        torch.zeros((60, 7)),
        torch.tensor([[1, 2], [0, 1]], dtype=torch.long)
    )

if q.shape != (60,) or not torch.isfinite(q).all():
    raise RuntimeError("Model inference validation failed.")

# Export dashboard-compatible checkpoint.
output = Path("/content/AEGIS_GAT_DQN_Seed1.pth")

torch.save(model.state_dict(), output)

print("SUCCESS: Architecture validation passed.")
print("SUCCESS: Model inference check passed.")
print("Exported:", output.name)

files.download(str(output))
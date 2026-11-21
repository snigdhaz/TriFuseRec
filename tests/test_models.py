import numpy as np
import torch
from src.models import SASRec
from src.fusion import fuse, Gate


def test_sasrec_no_nan_with_left_padding():
    torch.manual_seed(0)
    m=SASRec(20,d=16,max_len=6,heads=2);m.eval()
    seq=torch.tensor([[0,0,0,0,3,4],[1,2,3,4,5,6]])
    with torch.no_grad(): out=m(seq)
    assert torch.isfinite(out).all()


def test_sasrec_ignores_padding_tokens():
    torch.manual_seed(0)
    m=SASRec(20,d=16,max_len=6,heads=2);m.eval()
    with torch.no_grad():
        a=m(torch.tensor([[0,0,0,0,3,4]]))
        m.pos.weight[:4]=torch.randn(4,16)  # changing padded positions' embeddings must not matter
        b=m(torch.tensor([[0,0,0,0,3,4]]))
    assert torch.allclose(a,b,atol=1e-5)


def test_fuse_weights():
    z=np.random.default_rng(0).normal(size=(2,3,5)).astype(np.float32)
    assert np.allclose(fuse([1,0,0],z),z[:,0])
    w=np.array([[0,1,0],[.5,.5,0]],dtype=np.float32)
    assert np.allclose(fuse(w,z)[1],.5*z[1,0]+.5*z[1,1])
    g=Gate(4);x=torch.randn(7,4)
    assert torch.allclose(g(x).sum(-1),torch.ones(7))


def test_lightgcn_encode_and_bpr():
    import numpy as np
    from src.models import LightGCN
    torch.manual_seed(0)
    edges=np.array([[0,0],[0,1],[1,1],[2,2],[2,0]])
    m=LightGCN(3,3,edges,d=8,layers=2)
    u,i=m.encode()
    assert u.shape==(3,8) and i.shape==(3,8)
    loss=m.bpr(torch.tensor([0,1]),torch.tensor([0,1]),torch.tensor([2,2]))
    loss.backward();assert torch.isfinite(loss) and m.item.weight.grad is not None


def test_graph_sasrec_padding_and_fusion():
    from src.models import GraphSASRec
    torch.manual_seed(0)
    g=torch.randn(20,16)
    for fuse in ('add','init'):
        m=GraphSASRec(20,g,d=16,max_len=6,heads=2,fuse=fuse);m.eval()
        seq=torch.tensor([[0,0,0,0,3,4]])
        with torch.no_grad():
            a=m(seq);m.pos.weight[:4]=torch.randn(4,16);b=m(seq)
        assert torch.isfinite(a).all() and torch.allclose(a,b,atol=1e-5)
        assert torch.allclose(m.item_table()[0],torch.zeros(16))  # padding row stays zero
    # 'add' really uses the graph: changing g changes the scores
    m=GraphSASRec(20,g,d=16,max_len=6,heads=2,fuse='add');m.eval()
    with torch.no_grad():
        a=m(seq);m.graph[1:]=torch.randn(20,16);b=m(seq)
    assert not torch.allclose(a,b)

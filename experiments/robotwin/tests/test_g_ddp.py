"""Check distributed partition against the actual original DataLoader sampler."""
import torch
from torch.utils.data import DataLoader
from experiments.robotwin.scripts.train_g_ddp import epoch_batches


def test_original_global_sample_order_and_tail():
    for epoch in (1,9,49):
        original=DataLoader(list(range(36088)),batch_size=64,shuffle=True,drop_last=False,
                            generator=torch.Generator().manual_seed(42+epoch))
        a=epoch_batches(36088,42,epoch,0);b=epoch_batches(36088,42,epoch,1)
        assert len(a)==len(b)==564 and len(a[-1])==len(b[-1])==28
        expected=[x.tolist() for x in original]
        assert [x+y for x,y in zip(a,b)]==expected
        assert len(set(v for row in a+b for v in row))==36088


def test_equal_rank_mean_preserves_global_masked_reduction():
    torch.manual_seed(42)
    for n in (64,56):
        error=torch.rand(n,8,14)
        mask=torch.rand(n,8,1)>.3
        whole=(error*mask).mean()
        parts=[(e*m).mean() for e,m in zip(error.chunk(2),mask.chunk(2))]
        torch.testing.assert_close(torch.stack(parts).mean(),whole)

from .train import *
import tempfile


def main():
    assert len(jobs()) == 320
    x = torch.randn(6, 257, 768)
    for w, k in [(512, 51), (1024, 102), (1024, 205), (2048, 205), (4096, 205), (4096, 410)]:
        for arm in ["M0", "M1", "M3", "M6"]:
            m = build(arm, width=w, k=k)
            with torch.no_grad():
                h = m.both(x)[1] if isinstance(m, DPDG) else m.encode(x)
                assert (h.count_nonzero(1) == (k if arm in ["M1", "M6"] else w)).all()
                assert m(x).shape == (6, 200)
                z = x.clone()
                z[:, 0] = 0
                torch.testing.assert_close(m(x), m(z), rtol=0, atol=0)
            F.cross_entropy(m(x), torch.arange(6)).backward()
            assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in m.parameters())
    print("24 model checks passed")
    if "--cuda" not in sys.argv:
        return
    # Synthetic metadata and random tokens only. No dataset is accessed.
    class Toy:
        labels = np.repeat(np.arange(8), 16)
        image_ids = np.arange(128) + 1
        is_train = np.tile(np.arange(16) < 12, 8)
        validation = None
        x = torch.randn(128, 257, 768, dtype=torch.float16)

        def read(self, ii):
            return self.x[ii]

    b = Toy()
    with tempfile.TemporaryDirectory() as td, torch.cuda.stream(torch.cuda.Stream()):
        for mode in ("joint", "incremental-no-replay", "replay"):
            for group in [("M3", "M6", "M1"), ("M0",)]:
                us = []
                for a in group:
                    j = next(x for x in jobs() if x.mode == mode and x.arm == a)
                    j.ds = "toy"
                    j.n = 8
                    j.c["model_args"]["num_classes"] = 8
                    j.c["base_classes"] = 8 if mode == "joint" else 4
                    j.c["classes_per_stage"] = 2
                    j.d = Path(td) / mode / a
                    j.d.mkdir(parents=True)
                    j.row["分类头续训步数"] = 10 if j.replay else 0
                    p = protocol(b, j.c)
                    m = model(j)
                    us.append(
                        NS(
                            m=m,
                            opt=Stepper(m, legacy=a in ("M0", "M1")),
                            stream=torch.cuda.Stream(),
                            p=p,
                            hist=[],
                            j=j,
                            t=time.monotonic(),
                        )
                    )
                test = b.read(p.test_indices).to(D)
                loop(us, b, test)
                for u in us:
                    finish(u, b, test)
    print("12 CUDA training/reload checks passed")


if __name__ == "__main__":
    main()

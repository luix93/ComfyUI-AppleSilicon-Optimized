from types import SimpleNamespace
import pytest
from _patches.textgen_direct import speculative


@pytest.mark.parametrize("mode", [True, "auto", "dflash auto", "dflash8", "dflash16"])
def test_draft_only_checkpoint(mode):
    model = SimpleNamespace(modules=lambda: [SimpleNamespace(dflash=object())])
    assert speculative(model, mode)
    for plain in [False, "off", None, "3"]:
        assert not speculative(model, plain)


def test_existing_mtp_and_ordinary_models():
    native = SimpleNamespace(mtp=object(), _generate_mtp=lambda: None)
    model = SimpleNamespace(modules=lambda: [native])
    assert speculative(model, True)
    assert speculative(model, "3")
    assert not speculative(model, False)
    native.mtp = None
    assert not speculative(model, True)
    assert not speculative(model, "dflash8")

"""The leakage check must raise when a document lands in two splits (by id, text or gold fields)."""
import pytest

from src.data import check_no_leakage

FIELDS = {"company": "A SDN BHD", "date": "01/01/2018", "address": "1 JALAN X", "total": "9.00"}


def doc(id_, text="some text", fields=None):
    return {"id": id_, "text": text, "fields": fields or FIELDS}


def test_clean_split_passes():
    other = {**FIELDS, "total": "5.00"}
    check_no_leakage({"train": [doc("a")], "test": [doc("b", "other text", other)]})


@pytest.mark.parametrize("test_doc", [
    doc("a", "other text", {**FIELDS, "total": "5.00"}),   # same id
    doc("b", "some  TEXT", {**FIELDS, "total": "5.00"}),   # same OCR text (after normalisation)
    doc("b", "other text"),                                # same gold fields = re-scan of the same receipt
])
def test_overlap_raises(test_doc):
    with pytest.raises(ValueError, match="Leakage"):
        check_no_leakage({"train": [doc("a")], "test": [test_doc]})

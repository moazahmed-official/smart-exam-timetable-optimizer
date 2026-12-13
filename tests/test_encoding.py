import numpy as np
import pytest

from timetable.encoding import (
    decode,
    encode,
    random_chromosome,
    timetable_rows,
)


def test_decode_known_genes(tiny):
    slots, rooms = decode(tiny, [0, 3, 7])
    assert slots.tolist() == [0, 1, 3]
    assert rooms.tolist() == [0, 1, 1]


def test_every_gene_value_round_trips(tiny):
    for gene in range(tiny.n_gene_values):
        genes = np.full(tiny.n_exams, gene)
        assert np.array_equal(encode(tiny, *decode(tiny, genes)), genes)


@pytest.mark.parametrize(
    "bad",
    [[0, 1], [0, 1, 2, 3], [-1, 0, 1], [0, 1, 8], [0.0, 1.0, 2.0]],
    ids=["too short", "too long", "negative", "too large", "floats"],
)
def test_invalid_chromosomes_are_rejected(tiny, bad):
    with pytest.raises(ValueError):
        decode(tiny, bad)


def test_encode_rejects_out_of_range_room(tiny):
    with pytest.raises(ValueError):
        encode(tiny, [0, 0, 0], [0, 1, 2])


def test_random_chromosome_is_valid_and_reproducible(tiny):
    first = random_chromosome(tiny, np.random.default_rng(1))
    second = random_chromosome(tiny, np.random.default_rng(1))
    assert np.array_equal(first, second)
    decode(tiny, first)


def test_timetable_rows_are_ordered_and_one_based(tiny):
    rows = timetable_rows(tiny, [7, 0, 3])
    assert [row["exam"] for row in rows] == ["E2", "E3", "E1"]
    assert rows[-1] == {
        "exam": "E1",
        "day": 2,
        "period": 2,
        "room": "small",
        "students": 2,
        "capacity": 1,
    }

from semiface.enclosure import find_enclosed_faces


class FakeFace:
    def __init__(self, area=1.0):
        self.area = area


class FakeModel:
    def __init__(self, count, edges):
        self.faces = {i: FakeFace(area=1.0 + i) for i in range(count)}
        self._adj = {i: set() for i in range(count)}
        for a, b in edges:
            self._adj[a].add(b)
            self._adj[b].add(a)

    def neighbors(self, face):
        return sorted(self._adj[face])


def test_enclosed_region_is_found():
    # 1-2-3 is the feature ring around 4; 0/5 are outside.
    model = FakeModel(6, [
        (0, 1), (0, 2), (5, 2), (5, 3),
        (1, 4), (2, 4), (3, 4),
    ])
    assert find_enclosed_faces(model, {1, 2, 3}, {0, 5}) == [4]


def test_region_with_escape_is_not_enclosed():
    model = FakeModel(6, [
        (0, 1), (0, 2), (5, 2), (5, 3),
        (1, 4), (2, 4), (3, 4), (0, 4),
    ])
    assert find_enclosed_faces(model, {1, 2, 3}, {0, 5}) == []

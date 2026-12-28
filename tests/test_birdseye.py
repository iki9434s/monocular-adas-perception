from src.birdseye import BirdsEye


def test_pixels_by_hand():
    view = BirdsEye(width=600, height=200, max_forward=60)  # 10 pixels per metre
    assert view.pixel(0, 0) == (0, 100)
    assert view.pixel(30, 2) == (300, 120)    # 2 m to the right is drawn lower
    assert view.pixel(30, -2) == (300, 80)


def test_path_is_the_strip_ahead():
    view = BirdsEye(600, 200, max_forward=60, path_half_width=1.5)
    assert view.in_path(-1.4) and not view.in_path(1.6)


def test_far_objects_do_not_break_drawing():
    view = BirdsEye(600, 200)
    assert view.draw([(500, 90, None, 0, (0, 255, 0)), (20, 1, 18, 1, (0, 255, 0))]).shape == (200, 600, 3)

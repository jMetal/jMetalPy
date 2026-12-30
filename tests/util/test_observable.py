from jmetal.util.observable import DefaultObservable, TimeCounter


class TestTimeCounter:
    def test_should_not_share_the_default_observable(self):
        first, second = TimeCounter(delay=1), TimeCounter(delay=1)

        assert first.observable is not second.observable

    def test_should_use_the_given_observable(self):
        observable = DefaultObservable()

        assert TimeCounter(delay=1, observable=observable).observable is observable

    def test_should_not_keep_the_program_running(self):
        assert TimeCounter(delay=1).daemon

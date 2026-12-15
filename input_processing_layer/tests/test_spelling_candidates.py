from business_layer.spell_corrector import SpellCorrector


def test_missing_letter_candidates():
    corrector = SpellCorrector()
    for typo, expected in [('hw', 'how'), ('yu', 'you'), ('modl', 'model'),
                           ('tll', 'tell'), ('wht', 'what'), ('soc', 'socket')]:
        assert expected in corrector.candidates(typo)


def test_missing_letter_prior():
    corrector = SpellCorrector()
    ranked = corrector.rank_candidates('yo', {'you': -3.0, 'to': -2.0})
    assert ranked[0][1] == 'you'


def test_context_can_override_prior():
    corrector = SpellCorrector()
    ranked = corrector.rank_candidates('soc', {'sock': -5.0, 'socket': -1.0})
    assert ranked[0][1] == 'socket'

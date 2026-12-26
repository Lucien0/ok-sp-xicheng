"""高分稳过策略单测：纯策略边界、多手斩杀、废牌滤牌与商店联动。"""
from copy import deepcopy
import unittest
from unittest.mock import patch

from src.daily_flow.modules import vine_plan
from src.daily_flow.modules.vine_shop import Offer
from src.daily_flow.vine_engine import es_value, highscore


class VineHighscoreTest(unittest.TestCase):
    CARDS = tuple('aY aR qY tR tG 7B 6Y 4G'.split())

    def test_policy_registered_without_changing_default(self):
        self.assertIn(vine_plan.HIGHSCORE_POLICY, vine_plan.POLICIES)
        self.assertEqual(vine_plan.ES_POLICY, '上游新策略 E_s')

    def test_exact_finish_and_last_stand_order(self):
        st = vine_plan.Strategy()
        st.policy = vine_plan.HIGHSCORE_POLICY
        st.knowers = [dict(id='named', name='最后一战')]
        cards = 'aB aY aR kB kG 8Y 6R 3G'.split()
        first = st.decide(cards, 0, 2, 1100, {})
        self.assertEqual(st.decision_trace['path'], 'highscore')
        self.assertEqual(st.decision_trace['scoring_mode'], 'enhanced')
        self.assertEqual(first[0], 'play')
        self.assertTrue(set(first[1]).isdisjoint(range(5)))

    def test_supports_all_roles_and_masked_cards_without_mutating_state(self):
        cards = 'aB kR ?? 9B 8B 7B 4G 2R'.split()
        for role in (1, 3, 6):
            st = vine_plan.Strategy()
            st.policy = vine_plan.HIGHSCORE_POLICY
            st.role = role
            action, idx, kind, score = st.decide(cards, 2, 3, 900, {})
            self.assertEqual(st.decision_trace['path'], 'highscore')
            self.assertIn(action, ('play', 'discard'))
            self.assertTrue(1 <= len(idx) <= 5)
            self.assertNotIn(2, idx)
            self.assertGreater(score, 0)

    def test_reproducible_and_no_state_mutation(self):
        hand = list(map(vine_plan.convert, self.CARDS))
        st = dict(plays=3, disc=2, last_play=False, levels={}, knowers=[], seen=[],
                  money=10, cur_round='3/14', enhanced=True)
        before = deepcopy(st)
        first = highscore.choose(hand, st, 900)
        second = highscore.choose(hand, st, 900)
        self.assertEqual(first, second)
        self.assertEqual(st, before)
        vine_plan.check_action(first[0], first[1], len(hand), 2)

    def test_reuses_enhanced_shop_on_role1_14_rounds(self):
        st = vine_plan.Strategy()
        st.policy = vine_plan.HIGHSCORE_POLICY
        st.role = 1
        st.round = '2/14'
        st.round_shape = (8, 3, 3)
        offer = Offer('苦修', (0, 0), 24, (0, 0), (894, 475), price=5, category='white',
                      name='苦修', owned=0, description='按剩余弃牌次数增加可信度', capacity=6)
        with patch.object(es_value.ValueShop, 'choose', return_value=('buy', 0, None)):
            self.assertEqual(st.prefer([offer]), offer)
        self.assertTrue(st.should_refresh(25, 4, 0))

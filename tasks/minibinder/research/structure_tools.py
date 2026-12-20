"""Research may inspect public structures; only runtime may submit formal C/B/Q."""
from threading import RLock

TOOLS = ('register_candidates', 'predict_complex', 'predict_affinity', 'score_ipsae', 'simulation_status')


class ResearchStructureTools:
    def __init__(self, tools, round_number):
        self.tools, self.round_number = tools, round_number
        self.lock = RLock()

    def dispatch(self, name, arguments):
        with self.lock:
            if name not in TOOLS:
                raise ValueError('Research structure tools cannot submit formal computation or wet experiments')
            if name == 'register_candidates':
                if any(row.get('round') != self.round_number for row in arguments['candidates']):
                    raise ValueError('Register structures only for the current research round')
            return self.tools.dispatch(name, arguments)

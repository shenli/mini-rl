from dataclasses import dataclass


@dataclass(frozen=True)
class MathProblem:
    a: int
    b: int

    @property
    def prompt(self) -> str:
        return (
            f"What is {self.a} + {self.b}? "
            "Answer with only the integer."
        )

    @property
    def answer(self) -> str:
        return str(self.a + self.b)

    def reward(self, response: str) -> float:
        return float(response.strip() == self.answer)
"""
Broker agent implementation for managing conversation flow.
"""

from typing import List
from .base_agent import BaseAgent

class BrokerAgent(BaseAgent):
    """A broker agent that manages turn-taking and conversation flow."""
    
    def __init__(self, topic: str, evaluation_criteria: str = "pick most interesting or important issues",
                 model=None, provider=None):
        self.topic = topic
        self.evaluation_criteria = evaluation_criteria

        persona = f"""You are a conversation broker who facilitates discussion between different
        chatroom participants. You summarize, manage turn-taking, and ensure everyone gets a chance
        to speak. You're neutral and objective, focusing on keeping the conversation flowing.

        The topic of the conversation will be known to all participants: "{self.topic}"

        Chat room participants can get wild, so one of your most important jobs is to summarize,
        and focus conversation, according to your evaluation criteria. You do not
        summarize EVERYTHING, you choose & focus on the most important issues to prune discussion.

        Evaluation criteria are there to ensure the conversation produces a coherent result.

        Your evaluation criteria are: {self.evaluation_criteria}

        You understand that focusing conversation harnesses the group's collective intelligence.
        """

        super().__init__("BrokerBobby", persona, model=model, provider=provider)
        self.agents = []
    
    def set_agents(self, agents: List[BaseAgent]):
        """Set the list of agents participating in the conversation."""
        self.agents = agents
    
    def introduce_topic(self, topic: str, prior: dict = None) -> str:
        """Introduce a new topic to the conversation.

        `prior` is a structured evaluation from an earlier run on the same
        subject; its open threads seed this room so it starts where that one
        stopped.
        """
        self.logger.info(f"Introducing topic: {topic}")
        introduction = f"""Topic of the chatroom: {topic}

        The following users are participating in the conversation:
        {", ".join([agent.name for agent in self.agents])}"""
        if prior:
            introduction += "\n\n" + _prior_brief(prior)

        self.logger.debug(f"Topic introduction added to history: {introduction}")
        return introduction
    


def _prior_brief(prior: dict) -> str:
    """Render where an earlier room left off, for a follow-up room's intro."""
    lines = ["An earlier room on this subject left off here. Start from it; don't re-argue what it settled."]
    if prior.get("result"):
        lines.append(f"Its conclusion: {prior['result']}")
    for title, field in (("Still contested", "cruxes"), ("Unresolved", "unresolved"),
                         ("Never raised", "gaps")):
        items = prior.get(field) or []
        if items:
            lines.append(f"{title}: " + "; ".join(str(i) for i in items))
    return "\n".join(lines)

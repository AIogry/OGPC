from agents.coghp import CoGHPAgent
from agents.crl import CRLAgent
from agents.gcbc import GCBCAgent
from agents.gciql import GCIQLAgent
from agents.gcivl import GCIVLAgent
from agents.hiql import HIQLAgent
from agents.mqe import MQEAgent
from agents.ota import OTAAgent
from agents.qrl import QRLAgent
from agents.sac import SACAgent

agents = dict(
    coghp=CoGHPAgent,
    ota=OTAAgent,
    mqe=MQEAgent,
    crl=CRLAgent,
    gcbc=GCBCAgent,
    gciql=GCIQLAgent,
    gcivl=GCIVLAgent,
    hiql=HIQLAgent,
    qrl=QRLAgent,
    sac=SACAgent,
)

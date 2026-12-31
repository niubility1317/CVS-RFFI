"""N607 observed costs, unreflected growth and OSR preference. No live service calls."""
from dispatch import MARGIN,RUN,choices,measured_reservation

def test():
    pred=measured_reservation(658)
    cache=measured_reservation(1314)
    fit=measured_reservation(3236)
    assert pred<cache<fit and fit>=3236*1.25+896
    cards={g:(str(g),0) for g in range(8)}
    cards[4]=("4",MARGIN+pred)
    assert choices(cards,{},{},pred)==[4]
    assert not choices(cards,{},{},pred+1)
    job={"REC":{"reservations":[dict(gpu=4,pid=101,peak_mib=fit)]}}
    assert not choices(cards,{("4",101):3236},job,pred)
    assert choices(cards,{("4",101):fit},job,pred)==[4]
    cards[4]=("4",8444)
    blocked={"OSR":{"ready":[{"peak_mib":12000}]}}
    assert not choices(cards,{},blocked,pred)
    cards[6]=("6",4500)
    assert choices(cards,{},blocked,pred)==[6]
    assert choices(cards,{},{},pred)==[4,6]
    crowded={"other":{"reservations":[dict(gpu=6,pid=1,peak_mib=1),dict(gpu=6,pid=2,peak_mib=1)]},
             "self":dict(job=None,run_id=RUN,reservations=[dict(gpu=4,pid=3,peak_mib=1)])}
    assert choices(cards,{},crowded,pred)==[6,4]
    cards[6]=("6",0)
    assert choices(cards,{},crowded,pred)==[4]
    print("PASS",pred,cache,fit,"card margin",MARGIN)


if __name__=="__main__":
    test()

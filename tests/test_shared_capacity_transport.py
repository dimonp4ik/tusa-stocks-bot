from types import SimpleNamespace
import requests
import pytest
from flask import Flask
from src.shared_capacity_transport import (LocalCapacityTransport,RemoteCapacityTransport,
    CapacityUnavailable,CapacityError,register_capacity_api,from_environment,PREFIX,MAX_BODY)
import test_shared_capacity_store as fixtures
claim=fixtures.claim
view=fixtures.view
store=fixtures.store

TOKEN='x'*48


@pytest.fixture
def app(store):
    app=Flask(__name__)
    register_capacity_api(app,LocalCapacityTransport(store,TOKEN))
    return app


def test_capacity_api_requires_auth_and_does_not_disclose_rejected_payload(app):
    with app.test_client() as c:
        assert c.post(PREFIX+'/status',json={}).status_code==401
        assert c.get(PREFIX+'/status').status_code==405
        response=c.post(PREFIX+'/reserve',json={'owner':'not-valid','account':'private-test-value'},
            headers={'Authorization':'Bearer '+TOKEN})
        assert response.status_code==400
        assert 'private-test-value' not in response.get_data(as_text=True)
        assert TOKEN not in response.get_data(as_text=True)


def test_capacity_api_bounds_request_body(app):
    with app.test_client() as c:
        response=c.post(PREFIX+'/status',data=b'x'*(MAX_BODY+1),
            headers={'Authorization':'Bearer '+TOKEN},content_type='application/json')
        assert response.status_code==413


def test_remote_request_is_https_no_redirect_and_round_trips_to_local_store(app,store):
    calls=[]
    class Session:
        def post(self,url,**kwargs):
            calls.append((url,kwargs))
            with app.test_client() as c:
                response=c.post(url.split('https://coordinator.test',1)[1],
                    headers=kwargs['headers'],json=kwargs['json'])
                return SimpleNamespace(status_code=response.status_code,json=response.get_json)
    remote=RemoteCapacityTransport('https://coordinator.test',TOKEN,session=Session())
    result=remote.call('reserve',dict(owner='stocks',epoch=store.status()['epoch'],
        claim=claim('first'),snapshot=view(store)))
    assert result['allowed']
    again=remote.call('reserve',dict(owner='stocks',epoch=store.status()['epoch'],
        claim=claim('first'),snapshot=view(store)))
    assert again['claim_id']==result['claim_id']
    assert calls[0][1]['allow_redirects'] is False
    assert calls[0][1]['timeout']==(2,3)
    assert TOKEN not in calls[0][0]


@pytest.mark.parametrize('url',['http://coordinator.test','https://user:secret@coordinator.test',
    'https://coordinator.test?token=secret','https://coordinator.test/path','https://coordinator.test:1234'])
def test_remote_refuses_endpoint_that_could_expose_auth(url):
    with pytest.raises(CapacityError,match='HTTPS origin'):
        RemoteCapacityTransport(url,TOKEN)


def test_remote_timeout_and_redirect_fail_closed_without_secret_in_error():
    class Session:
        def post(self,*a,**k):
            raise requests.Timeout('sensitive request '+TOKEN)
    remote=RemoteCapacityTransport('https://coordinator.test',TOKEN,session=Session())
    with pytest.raises(CapacityUnavailable) as err:
        remote.call('status',{})
    assert TOKEN not in str(err.value)
    remote.session=SimpleNamespace(post=lambda *a,**k:SimpleNamespace(status_code=302))
    with pytest.raises(CapacityUnavailable):
        remote.call('status',{})


def test_shared_mode_cannot_silently_activate_without_persistent_local_database(tmp_path):
    assert from_environment('crypto',{}) is None
    env=dict(SHARED_CAPACITY_MODE='local',SHARED_CAPACITY_TOKEN=TOKEN)
    with pytest.raises(CapacityError,match='persistent'):
        from_environment('crypto',env)
    env.update(RAILWAY_VOLUME_MOUNT_PATH=str(tmp_path),DB_PATH=str(tmp_path/'signals.db'))
    local=from_environment('crypto',env)
    assert isinstance(local,LocalCapacityTransport)
    assert not local.call('status',{})['ready']
    env['SHARED_CAPACITY_DB_PATH']=str(tmp_path.parent/'outside.sqlite')
    with pytest.raises(CapacityError,match='mounted volume'):
        from_environment('crypto',env)
    env['SHARED_CAPACITY_MODE']='remote'
    with pytest.raises(CapacityError,match='role'):
        from_environment('crypto',env)

@pytest.mark.parametrize('first_response',[502, requests.ReadTimeout('simulated dropped response')])
def test_sync_retry_recovers_after_committed_response_is_lost(app,store,first_response):
    payload=dict(owner='stocks',instance='stocks-instance',positions=[dict(claim('retained'),state='OPEN')])
    replies=[]
    class Session:
        def post(self,url,**kwargs):
            with app.test_client() as client:
                response=client.post(PREFIX+'/sync',headers=kwargs['headers'],json=kwargs['json'])
            replies.append(response.get_json()['result'])
            if len(replies)==1:
                if isinstance(first_response,Exception):
                    raise first_response
                return SimpleNamespace(status_code=first_response)
            return SimpleNamespace(status_code=response.status_code,json=response.get_json)
    remote=RemoteCapacityTransport('https://coordinator.test',TOKEN,session=Session())
    result=remote.call('sync',payload)
    assert len(replies)==2
    assert result==replies[0]
    assert store.status()['active_claims']==1


@pytest.mark.parametrize('action,status,calls',[
    ('sync',401,1),('sync',502,2),('reserve',400,1),('reserve',502,2),('begin',502,1),('release',502,1),
])
def test_remote_retries_only_transient_sync_and_reserve_failures(action,status,calls):
    observed=[]
    def post(url,**kwargs):
        observed.append(url)
        return SimpleNamespace(status_code=status)
    remote=RemoteCapacityTransport('https://coordinator.test',TOKEN,session=SimpleNamespace(post=post))
    with pytest.raises(CapacityUnavailable):
        remote.call(action,{})
    assert len(observed)==calls


@pytest.mark.parametrize('first_response',[504,requests.ReadTimeout('reserve response lost')])
def test_reserve_retry_recovers_the_committed_claim_without_creating_another(app,store,first_response):
    payload=dict(owner='stocks',epoch=store.status()['epoch'],claim=claim('first'),snapshot=view(store))
    observed=[]

    def post(url,**kwargs):
        assert kwargs['json']==payload
        with app.test_client() as client:
            response=client.post(PREFIX+'/reserve',headers=kwargs['headers'],json=kwargs['json'])
        observed.append(response.get_json()['result'])
        if len(observed)==1:
            if isinstance(first_response,Exception):
                raise first_response
            return SimpleNamespace(status_code=first_response)
        return SimpleNamespace(status_code=response.status_code,json=response.get_json)

    remote=RemoteCapacityTransport('https://coordinator.test',TOKEN,session=SimpleNamespace(post=post))
    recovered=remote.call('reserve',payload)
    assert len(observed)==2
    assert recovered['allowed'] and recovered['state']=='RESERVED'
    assert recovered['claim_id']==observed[0]['claim_id']
    assert recovered['binding']==observed[0]['binding']
    assert store.status()['active_claims']==1

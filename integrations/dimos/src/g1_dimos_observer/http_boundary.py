"""Small restrictions around the real requests transport, without URL logging."""


def reject_redirect(response, *args, **kwargs):
    # requests invokes response hooks before considering a redirect. Reject
    # even a redirect within loopback: this capability has one fixed endpoint.
    if 300 <= response.status_code < 400:
        raise RuntimeError("Local bridge redirects are not allowed")
    return response


def configure_loopback_session(session):
    session.trust_env = False
    session.hooks.setdefault("response", []).append(reject_redirect)
    return session

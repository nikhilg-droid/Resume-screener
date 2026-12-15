def function_url_event(path, method="GET", origin=None):
    headers = {"host": "abc.lambda-url.ap-south-1.on.aws"}
    if origin:
        headers["origin"] = origin
    return {
        "version": "2.0", "routeKey": "$default", "rawPath": path, "rawQueryString": "",
        "headers": headers, "isBase64Encoded": False,
        "requestContext": {"http": {"method": method, "path": path, "protocol": "HTTP/1.1",
                                    "sourceIp": "127.0.0.1", "userAgent": "test"},
                           "domainName": "abc.lambda-url.ap-south-1.on.aws", "requestId": "r", "stage": "$default"},
    }


def test_lambda_handler_serves_the_api_through_a_function_url():
    from lambda_handler import handler
    out = handler(function_url_event("/api/health", origin="http://localhost:5173"), None)
    assert out["statusCode"] == 200
    assert '"ok"' in out["body"]
    assert out["headers"]["access-control-allow-origin"] == "http://localhost:5173"

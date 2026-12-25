local routes = {
  "/hotels?inDate=2015-04-09&outDate=2015-04-10&lat=37.7835&lon=-122.4165&distance=5",
  "/user?username=pilot&password=pilot",
}
local request_number = 0

request = function()
  request_number = request_number + 1
  local path = routes[((request_number - 1) % #routes) + 1]
  return wrk.format("GET", path)
end

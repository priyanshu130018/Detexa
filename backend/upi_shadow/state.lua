-- One ordered event per invocation. All keys belong to a dedicated standalone Redis.
local p=KEYS[1]
local call=redis.call
local kind,id,ts,u,r,d,category,amount,rail=unpack(ARGV)
local t=tonumber(ts)
local day=86400
local month=30*day
local before='('..ts
local function count(k,seconds)
    return call('ZCOUNT',p..k,t-seconds,before)
end
local function add(k,member,seconds)
    call('ZREMRANGEBYSCORE',p..k,'-inf','('..(t-seconds))
    call('ZADD',p..k,t,member)
end
local function number(k,field)
    return tonumber(call('HGET',p..k,field) or '0')
end
local clock=tonumber(call('GET',p..'time') or '0')
if t<clock then return 'late' end
local ref=call('HGET',p..'tx',id)
if kind~='payment' then
    if not ref then return 'unknown' end
    local payer,payee,when=string.match(ref,'^([^:]+):([^:]+):(%d+)$')
    if t<=tonumber(when) then return 'invalid_time' end
    if call('SADD',p..'seen:'..kind,id)==0 then return 'duplicate' end
    if kind=='failed' then
        add('fails:'..payer,id,day)
    else
        call('ZADD',p..'reports:'..payee,'NX',t,payer)
    end
    call('SET',p..'time',ts)
    return 'recorded'
end
if ref then
    if call('GET',p..'pending')==id then return call('LRANGE',p..'vector',0,-1) end
    return 'duplicate'
end
local user='u:'..u
local last=number(user,'t')
if last==t then return 'payer_tie' end
local payee='r:'..r
local pair='pair:'..u..':'..r
local dev='dev:'..u..':'..d
local n=number(user,'n')
local pn=number(pair,'n')
local dn=number(dev,'n')
local function gap(k)
    local v=number(k,'t')
    if v==0 then return -1 end
    return t-v
end
local pg=gap(pair)
local function same(field,value)
    if call('HGET',p..user,field)==value then return 1 end
    return 0
end
-- Timestamp batches preserve strict < t semantics for shared keys.
local function prior(k,field)
    local value=number(k,field)
    if number(k,'t')==t then value=value-number(k,'batch'..field) end
    return value
end
local log=math.log(tonumber(amount))
local function deviation(k)
    local c=prior(k,'n')
    local delta=0
    if c>0 then delta=log-prior(k,'sum')/c end
    if number(k,'t')~=t then
        call('HSET',p..k,'t',ts,'batchn',0,'batchsum',0,'batchfresh',0)
    end
    call('HINCRBY',p..k,'n',1)
    call('HINCRBY',p..k,'batchn',1)
    call('HINCRBYFLOAT',p..k,'sum',log)
    call('HINCRBYFLOAT',p..k,'batchsum',log)
    return string.format('%.15g',delta)
end
local values={n,count('a:'..u,3600),count('a:'..u,day),count('a:'..u,month),
 count('fails:'..u,day),number(user,'amount'),gap(user),pn,
 count('b:'..r,day),count('b:'..r,month),dn,prior(payee,'fresh'),prior(payee,'n'),
 gap(dev),pg,same('recipient',r),same('device',d),
 count('new:'..r,month),count('new:'..r,2*month),count('rare:'..r,month),
 count('used:'..dev,month),count('five:'..r,month),count('twenty:'..r,month),
 call('ZCOUNT',p..'reports:'..r,'-inf',before)}
for _,k in ipairs({'category:'..category,'payer:'..u,'type:'..u..':'..rail,payee}) do
    table.insert(values,deviation(k))
end
if pn==0 then
    call('HINCRBY',p..payee,'fresh',1)
    call('HINCRBY',p..payee,'batchfresh',1)
    add('new:'..r,id,2*month)
    if n>=5 then add('five:'..r,id,month) end
    if n>=20 then add('twenty:'..r,id,month) end
end
if pg<0 or pg>month then add('rare:'..r,id,month) end
add('a:'..u,id,month)
add('b:'..r,id,month)
add('used:'..dev,id,month)
call('HSET',p..pair,'n',pn+1,'t',ts)
call('HSET',p..dev,'n',dn+1,'t',ts)
call('HSET',p..user,'n',n+1,'t',ts,'recipient',r,'device',d)
call('HINCRBY',p..user,'amount',amount)
call('HSET',p..'tx',id,u..':'..r..':'..ts)
call('SET',p..'time',ts)
call('SETNX',p..'origin',ts)
table.insert(values,t-tonumber(call('GET',p..'origin')))
call('SET',p..'pending',id)
call('DEL',p..'vector')
call('RPUSH',p..'vector',unpack(values))
return values

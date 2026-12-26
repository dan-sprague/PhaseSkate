using PhaseSkate


function schools((; mu, tau, z), (; y, sigma))
    lp = normal_lpdf(mu, 0.0, 5.0) + cauchy_lpdf(tau, 0.0, 5.0)
    for j in eachindex(y)
        lp += normal_lpdf(z[j], 0.0, 1.0)
        lp += normal_lpdf(y[j], mu + tau * z[j], sigma[j])
    end
    return lp
end

data = (y     = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

model = Model(schools, (mu = Reals(), tau = Positive(), z = Reals(8)), data)

ch = sample(model, 2000; warmup = 1000, chains = 4)


mean(ch, :mu)
ci(ch, :tau)
min_ess(ch)
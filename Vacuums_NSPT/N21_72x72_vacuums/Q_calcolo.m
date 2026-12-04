for i=1:72
    for j=1:72 
        U_p(i,j)=U0_Q4(i,j)*get_plus(U1_Q4,0,i,j)*conj(get_plus(U0_Q4,1,i,j))*conj(U1_Q4(i,j)); 
    end
end 


function res = get_plus(U,dir,i,j)

    switch dir 
        case 0
            if i==72
               res = U(1,j);
            else 
               res = U(i+1,j);
            end 
        case 1
            if j==72
                res = U(i,1);
            else
                res = U(i,j+1);
            end 
    end



end 